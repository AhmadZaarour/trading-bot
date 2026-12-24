"""Causal entry families, fill sequencing and independent research windows."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtest import experiments, study
from backtest.offline import SimulationBroker
from backtest.runner import Backtester
from backtest.spot_simulation import SpotBacktester
from config.settings import SettingsManager
from engine.risk import RiskManager
from indicators.features import add_indicators
from past_data.store import Dataset
from strategy import families


def candles(n=1000):
    index = pd.date_range("2022-01-01", periods=n, freq="h", name="open_time")
    x = np.arange(n)
    close = 100 + .02 * x + np.sin(x / 8) * 3
    return pd.DataFrame(dict(open=close, high=close + 1, low=close - 1, close=close,
                             volume=100 + x % 17, close_time=(index + pd.Timedelta(hours=1)).as_unit("ms").asi8 - 1),
                        index=index)


class EntryTests(unittest.TestCase):
    def test_every_family_is_prefix_stable(self):
        raw = candles()
        full = families.entry_signals(add_indicators(raw), "1h")
        self.assertEqual(tuple(full), families.FAMILIES)
        for end in (513, 623, 800):
            prefix = families.entry_signals(add_indicators(raw.iloc[:end]), "1h")
            for key in full:
                pd.testing.assert_series_equal(full[key].loc[prefix[key].index], prefix[key])

    def test_higher_direction_waits_for_the_full_candle(self):
        df = candles(204).assign(close=np.arange(204, dtype=float) + 100)
        df.loc[df.index[-4:], "close"] = 1
        signal = families.higher_direction(df, pd.Timedelta(hours=1))
        self.assertTrue((signal.iloc[:199] == 0).all())
        self.assertEqual(signal.iloc[199:203].tolist(), [1, 1, 1, 1])
        self.assertEqual(signal.iloc[203], 0)

    def test_distinct_trigger_conditions_and_mirrored_direction(self):
        df = candles(24).assign(close=100., high=101., low=99., volume=100.,
                                volume_sma_20=100., atr=1., adx=24., rsi=50.,
                                ema_20=100., ema_50=99., ema_200=98., bb_low=97., bb_high=103.)
        df.loc[df.index[-1], ["close", "high", "rsi"]] = [102., 103., 63.]
        self.assertEqual(families.trend_following(df).iloc[-1], 1)
        self.assertEqual(families.momentum(df).iloc[-1], 1)
        self.assertEqual(families.breakout(df).iloc[-1], 0)
        df.loc[df.index[-1], "volume"] = 160.
        self.assertEqual(families.breakout(df).iloc[-1], 1)
        df.loc[df.index[-1], ["close", "rsi"]] = [98., 35.]
        self.assertEqual(families.momentum(df).iloc[-1], -1)
        self.assertEqual(families.breakout(df).iloc[-1], -1)
        df.loc[df.index[-2], ["close", "rsi"]] = [104., 75.]
        self.assertEqual(families.mean_reversion(df).iloc[-1], 0)
        df.loc[df.index[-1], "adx"] = 16.
        self.assertEqual(families.mean_reversion(df).iloc[-1], -1)


FLAT = (100, 100.5, 99.5, 100)


class ExitTests(unittest.TestCase):
    def replay(self, policy, bars, direction=1, spot=False, fee=0., slip=0., minimum=1):
        config = dict(SYMBOL="BTCUSDT", INTERVAL="1h", LOOKBACK=1,
                      RISK=dict(MAX_LEVERAGE=5, RISK_PER_TRADE=.02, MAX_BARS_PER_TRADE=20),
                      BACKTEST=dict(TAKER_FEE=fee, SLIPPAGE_BPS=slip, MIN_NOTIONAL=minimum,
                                    STEP_SIZE=.01, MIN_QTY=.01, TICK_SIZE=.01))
        broker = SimulationBroker(config)
        tester = (SpotBacktester(broker, None, None, config) if spot else
                  Backtester(RiskManager(broker), broker, None, None, config))
        frame = pd.DataFrame([FLAT, FLAT, *bars], columns=["open", "high", "low", "close"],
                             index=pd.date_range("2025-01-01", periods=len(bars)+2, freq="h"))
        frame["atr"] = 2.
        frame["ema_20"] = 100.
        signals = pd.Series(0, index=frame.index)
        signals.iloc[1] = direction
        trades, curve = tester.simulate_signals(frame, 1, signals, policy)
        self.assertAlmostEqual(curve[-1], 1000 + sum(t["pnl"] for t in trades))
        if tester.portfolio:
            self.assertFalse(tester.portfolio.reservations)
        return trades, curve

    def test_targets_and_next_open_fill(self):
        for policy, stop, target in (("fixed_rr", 99., 102.), ("atr", 97., 106.)):
            trade = self.replay(policy, [(100, 107, 100, 104)])[0][0]
            self.assertEqual((trade["entry_i"], trade["initial_sl"], trade["exit_price"]), (2, stop, target))
        self.assertEqual(self.replay("atr", [FLAT], -1, spot=True)[0], [])

    def test_stop_moves_apply_to_the_next_bar_only(self):
        for policy, expected in (("trailing", 101.), ("break_even", 100.)):
            trade = self.replay(policy, [(100, 104, 98, 103), (103, 103, 99, 101)])[0][0]
            self.assertEqual((trade["exit_price"], trade["bars_open"]), (expected, 2))
            self.assertEqual(trade["risk_per_unit"], 3.)
        short = self.replay("trailing", [(100, 101, 96, 97), (97, 100, 96, 99)], -1)[0][0]
        self.assertEqual(short["exit_price"], 99.)

    def test_dynamic_next_open_excludes_later_extremes_and_respects_stop_gap(self):
        first = (100, 101, 98, 99)
        trade = self.replay("dynamic", [first, (101, 110, 80, 90)])[0][0]
        self.assertEqual((trade["exit_reason"], trade["exit_price"]), ("dynamic", 101))
        self.assertAlmostEqual(trade["mae_r"], 2/3)
        gap = self.replay("dynamic", [first, (95, 99, 90, 94)])[0][0]
        self.assertEqual((gap["exit_reason"], gap["exit_price"]), ("stop", 95))

    def test_partial_realizes_once_and_marks_remaining_position(self):
        for spot in (False, True):
            trades, curve = self.replay("partial", [(100, 104, 99, 102), (102, 105, 98, 104),
                                                    (104, 107, 100, 106)], spot=spot, fee=.001, slip=5)
            t, = trades
            self.assertEqual(t["exit_reason"], "target")
            self.assertAlmostEqual(t["partial_qty"] + t["remaining_qty"], t["qty"])
            self.assertAlmostEqual(curve[2], 1000 - t["entry_fee"] + t["partial_gross"] - t["partial_fee"]
                                   + (102 - t["entry"]) * t["remaining_qty"])
            self.assertAlmostEqual(t["exit_fee"], t["partial_fee"] + t["remaining_qty"] * t["exit_price"] * .001)
            self.assertAlmostEqual(t["pnl"], t["quote_pnl"] - t["slippage_cost"] - t["fees"])

    def test_ambiguous_stop_first_and_partial_gap_priority(self):
        trade = self.replay("partial", [(100, 107, 95, 105)])[0][0]
        self.assertNotIn("partial_qty", trade)
        self.assertEqual(trade["exit_reason"], "stop")
        short = self.replay("partial", [FLAT, (96, 104, 95, 101)], -1)[0][0]
        self.assertEqual((short["partial_price"], short["exit_price"]), (96, 103))
        tiny = self.replay("partial", [(100, 105, 99, 101)], minimum=400)[0][0]
        self.assertNotIn("partial_qty", tiny)


class StudyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for target, name in (("past_data.store.ROOT", "data"), ("backtest.experiments.ROOT", "runs")):
            storage = patch(target, self.root / name)
            storage.start()
            self.addCleanup(storage.stop)
        self.symbols = ["BTCUSDT", "ETHUSDT"]
        for symbol in self.symbols:
            Dataset("futures", symbol, "1h").write(candles())
        self.settings = SettingsManager().defaults().with_overrides({
            "SYMBOL": self.symbols, "INTERVAL": "1h",
            "BACKTEST": {"START": "2022-01-21", "VALIDATION_START": "2022-01-25",
                         "HOLDOUT_START": "2022-02-01", "END": "2022-02-08",
                         "COMPARISON_MARKET": "futures", "SAVE_RESULTS": True, "LIMIT": 912},
        })
        self.config = self.settings.for_strategy_study()

    def test_history_is_cut_before_computing_indicators_and_warmup_precedes_start(self):
        with patch("backtest.study.add_indicators", wraps=add_indicators) as indicators:
            frame, first, _ = study.prepare(self.config, "futures", "BTCUSDT", "train")
        raw = indicators.call_args.args[0]
        self.assertEqual(raw.index[0], pd.Timestamp("2022-01-01"))
        self.assertEqual(raw.index[-1], pd.Timestamp("2022-01-24 23:00"))
        self.assertEqual(frame.index[first], pd.Timestamp("2022-01-21"))
        source = Dataset("futures", "BTCUSDT", "1h")
        source.write(candles().drop(candles().index[515]))
        with self.assertRaisesRegex(ValueError, "gaps"):
            study.prepare(self.config, "futures", "BTCUSDT", "train")

    def test_holdout_is_last_and_all_combinations_are_tested_without_preferences_changing(self):
        batches = []

        def schedule(fn, jobs):
            batches.append(jobs)
            return map(fn, jobs)

        rows = study.compare(self.config, schedule, ("momentum", "trend_following"), ("partial", "atr"))
        self.assertEqual([{job[3] for job in batch} for batch in batches],
                         [{"train", "validation"}, {"holdout", "double_cost"}])
        self.assertEqual(len(rows), 32)
        self.assertEqual(self.config, self.settings.for_strategy_study())
        for row in rows:
            self.assertAlmostEqual(row["net_pnl"] + 1000, row["final_balance"])
            if row["period"] in ("holdout", "double_cost"):
                self.assertEqual(row["first_bar"], "2022-02-01 00:00:00")
                self.assertEqual(row["bars"], 168)
        with self.assertRaises(ValueError):
            study.compare(self.config, map, policies=["atr", "atr"])

    def test_menu_is_offline_and_exports_reopenable_results(self):
        import main
        with patch("builtins.input", side_effect=["12", "5", "3", "y", "0"]), \
                patch("backtest.study.ProcessPoolExecutor") as pool, patch("main.run_testnet") as trade, \
                patch("requests.Session.request", side_effect=AssertionError), redirect_stdout(StringIO()) as output:
            pool.return_value.__enter__.return_value.map = map
            main.main(self.settings)
        trade.assert_not_called()
        self.assertIn("Holdout returns by pair", output.getvalue())
        report, = experiments.saved_reports()
        record = json.loads(report.with_name("results.json").read_text())
        self.assertEqual(record["results"]["families"], ["momentum"])
        self.assertEqual(record["results"]["policies"], ["atr"])
        self.assertEqual(set(record["data_sha256"]["futures"]), set(self.symbols))
        self.assertEqual(len(pd.read_csv(report.with_name("study.csv"))), 8)
