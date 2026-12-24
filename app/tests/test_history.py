"""Archive and local history tests with isolated files and no network."""

import hashlib
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import pandas as pd

import main
from backtest import experiments, optimize, regimes
from backtest.offline import HistoricalData
from config.settings import SettingsError, SettingsManager
from past_data.archives import Update, fetch_archive, sync
from past_data.klines import COLUMNS
from past_data.manage import datasets, date_window, manage
from past_data.store import Dataset


def candles(start="2024-01-01", bars=6, step="4h"):
    index = pd.date_range(start, periods=bars, freq=pd.Timedelta(step), name="open_time")
    close_time = (index + pd.Timedelta(step)).as_unit("ms").asi8 - 1
    return pd.DataFrame(dict(open=5.0, high=7.0, low=4.0, close=6.0, volume=10.0, close_time=close_time), index=index)


def archive(dataset, period, frame, microseconds=False):
    raw = frame.reset_index()
    raw["open_time"] = frame.index.as_unit("ms").asi8
    if microseconds:
        raw["open_time"] *= 1000
        raw["close_time"] = raw["close_time"] * 1000 + 999
    data = raw.reindex(columns=COLUMNS, fill_value=0).to_csv(header=dataset.market == "futures", index=False)
    content = BytesIO()
    with ZipFile(content, "w") as zipped:
        zipped.writestr(f"{dataset.symbol}-{dataset.interval}-{period}.csv", data)
    return Mock(status_code=200, content=content.getvalue())


class HistoryTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        storage = patch("past_data.store.ROOT", self.root / "data")
        storage.start()
        self.addCleanup(storage.stop)
        self.dataset = Dataset("spot", "btcusdt", "4h")
        self.session = Mock()
        self.settings = SettingsManager().defaults()

    def test_monthly_formats_and_timestamp_units(self):
        for market, microseconds in [("spot", False), ("spot", True), ("futures", False)]:
            dataset = Dataset(market, "BTCUSDT", "4h")
            self.session.get.return_value = archive(dataset, "2024-01", candles(), microseconds)
            result = fetch_archive(self.session, dataset, "2024-01")
            pd.testing.assert_frame_equal(result, candles(), check_index_type=False, check_freq=False)
            prefix = "spot" if market == "spot" else "futures/um"
            self.assertIn(f"/{prefix}/monthly/klines/BTCUSDT/4h/", self.session.get.call_args.args[0])

    def test_incremental_update_fills_gaps_and_retains_other_days(self):
        data = candles(bars=18)
        self.dataset.write(data.drop(data.index[[7, 8]]))
        self.assertEqual(self.dataset.gaps(self.dataset.read()), 2)
        self.session.get.return_value = archive(self.dataset, "2024-01", data)
        window = date_window("2024-01-02", "2024-01-03")
        self.assertEqual(sync(self.dataset, *window, self.session), Update(2, 18, 0))
        self.assertEqual(sync(self.dataset, *window, self.session), Update(0, 18, 0))
        self.session.get.assert_called_once()
        self.assertEqual(self.dataset.gaps(self.dataset.read()), 0)
        loaded = HistoricalData("spot").latest_df("BTCUSDT", "4h", limit=2)
        self.assertEqual(list(loaded.index), list(data.index[-2:]))

    def test_daily_repairs_an_incomplete_month_without_duplicating_bars(self):
        data = candles(bars=12)
        self.session.get.side_effect = [
            archive(self.dataset, "2024-01", data.drop(data.index[9])),
            archive(self.dataset, "2024-01-02", data.iloc[6:]),
        ]
        result = sync(self.dataset, "2024-01-01", "2024-01-03", self.session)
        self.assertEqual(result, Update(12, 12, 0))
        self.assertEqual(self.session.get.call_count, 2)
        self.assertIn("2024-01-02.zip", self.session.get.call_args.args[0])
        self.assertTrue(self.dataset.read().index.is_unique)

    def test_daily_fallback_and_unpublished_candles(self):
        self.session.get.side_effect = [
            Mock(status_code=404), archive(self.dataset, "2024-01-31", candles("2024-01-31")),
            Mock(status_code=404),
        ]
        with patch("past_data.archives.utc_today", return_value=pd.Timestamp("2024-02-02")):
            result = sync(self.dataset, "2024-01-31", "2024-02-02", self.session)
        self.assertEqual(result, Update(6, 6, 6))
        self.assertIn("/daily/", self.session.get.call_args.args[0])
        self.assertEqual(self.dataset.read().index[-1], pd.Timestamp("2024-01-31 20:00"))

    def test_bad_data_does_not_replace_existing_file(self):
        data = candles()
        self.dataset.write(data)
        before = self.dataset.path.read_bytes()
        for frame in (pd.concat([data, data]), data.iloc[::-1], data.shift(freq="1min"),
                      data.assign(close_time=0), data.assign(volume=-1), data.assign(close=9),
                      data.assign(high=float("inf")), data.assign(low="bad"), data.drop(columns="open")):
            with self.assertRaises(ValueError):
                self.dataset.write(frame)
        with patch("past_data.store.utc_today", return_value=data.index[0]), self.assertRaisesRegex(ValueError, "incomplete"):
            self.dataset.write(data)
        for response in (Mock(status_code=200, content=b"bad"), archive(self.dataset, "2024-01", candles("2024-02-01"))):
            self.session.get.return_value = response
            with self.assertRaises(ValueError):
                sync(self.dataset, "2024-01-01", "2024-01-03", self.session)
        with patch.object(pd.DataFrame, "to_parquet", side_effect=OSError), self.assertRaises(OSError):
            self.dataset.write(data)
        self.assertEqual(self.dataset.path.read_bytes(), before)
        self.assertEqual(list(self.dataset.path.parent.iterdir()), [self.dataset.path])

    def test_check_includes_missing_edges_and_is_offline(self):
        self.dataset.write(candles().iloc[1:-1])
        with patch("past_data.manage.archive_session") as session, redirect_stdout(StringIO()) as out:
            self.assertFalse(manage([self.dataset], *date_window("2024-01-01", "2024-01-02"), check=True))
            self.assertIn("2 missing", out.getvalue())
            session.assert_not_called()
        pd.read_parquet(self.dataset.path).assign(symbol="ETHUSDT").to_parquet(self.dataset.path)
        with self.assertRaisesRegex(ValueError, "wrong symbol"):
            self.dataset.read()

    def test_auto_pins_source_and_rejects_mixed_comparisons(self):
        self.assertEqual(self.settings.for_backtest()["BACKTEST"]["DATA_SOURCE"], "bundled")
        dataset = Dataset("spot", "XRPUSDT", "1h")
        dataset.write(candles(step="1h"))
        self.assertEqual(self.settings.for_backtest("spot")["BACKTEST"]["DATA_SOURCE"], "managed")
        with self.assertRaisesRegex(SettingsError, "Mixed"):
            self.settings.for_backtest()
        with self.assertRaisesRegex(SettingsError, "No managed"):
            self.settings.with_overrides({"BACKTEST": {"DATA_SOURCE": "managed"}}).for_backtest("futures")
        self.assertEqual(dataset.source("bundled").name, "spot_3y.csv")
        dataset.path.write_bytes(b"bad")
        with self.assertRaises(ValueError):
            HistoricalData("spot").latest_df("XRPUSDT", "1h")

    def test_managed_report_and_experiment_use_matching_history(self):
        self.dataset.write(candles())
        settings = self.settings.with_overrides({"SYMBOL": ["BTCUSDT", "ETHUSDT"], "INTERVAL": "4h",
                                                 "BACKTEST": {"COMPARISON_MARKET": "spot"}})
        config = settings.for_backtest()
        with self.assertRaisesRegex(ValueError, "warmup"):
            main.run_backtest("spot", config)
        report = optimize.report({"spot": {}}, {"spot": None}, config)
        self.assertIn("BTCUSDT 4h", report)
        self.assertNotIn("missing hour", report)
        self.assertIn("BTCUSDT 4h", regimes.report(config, {}))
        with patch.object(experiments, "ROOT", self.root / "experiments"):
            experiments.save_experiment(config, "comparison", ["spot"], {}, report)
            record = json.loads(experiments.saved_reports()[0].with_name("results.json").read_text())
        self.assertEqual(record["data_sha256"]["spot"], hashlib.sha256(self.dataset.path.read_bytes()).hexdigest())

    def test_range_and_dataset_validation(self):
        self.assertEqual(len(datasets("both", ["btcusdt", "ETHUSDT"], ["1h", "4h"])), 8)
        for pairs, steps in [(["../BTCUSDT"], ["1h"]), (["BTCUSDT", "btcusdt"], ["1h"]),
                             (["BTCUSDT"], ["1h", "1h"]), (["BTCUSDT"], ["1M"])]:
            with self.assertRaises(ValueError):
                datasets("both", pairs, steps)
        for end in ("2024-01-01", "2024-02-31", "2099-01-01"):
            with self.assertRaises(ValueError):
                date_window("2024-01-01", end)
        with self.assertRaises(SettingsError):
            self.settings.with_overrides({"BACKTEST": {"DATA_SOURCE": "invalid"}})
