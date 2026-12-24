import io
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import requests

from cli.menu import next_run
from cli.settings_menu import Editor
from config.settings import SettingsManager
from paper import feed, journal, reports, session
from paper.__main__ import main
from paper.account import benchmark, plan
from paper.engine import process
from strategy.simple_strategy import SimpleStrategy


LONG = {"signal": "long", "entry": 100., "sl": 90., "tp": 110.}


def candles(n=510):
    index = pd.date_range(end="2025-01-06 09:00", periods=n, freq="h", name="open_time")
    return pd.DataFrame({"open": 100., "close": 100., "low": 99., "high": 101., "volume": 100.,
                         "close_time": (index + pd.Timedelta(hours=1)).as_unit("ms").asi8 - 1}, index=index)


class PaperTests(unittest.TestCase):
    def start_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "journal.sqlite3"
        self.db = journal.connect(self.path)
        self.addCleanup(lambda: self.db.close())
        self.settings = SettingsManager().defaults()
        self.config = plan(self.settings, "futures")
        self.raw = candles()
        self.reference = self.start_patch(patch("paper.engine.benchmark", return_value={
            "source": "local history", "start": "2024-01-01", "end": "2024-12-31", "trades": 50, "expectancy_r": .25}))
        self.signal = self.start_patch(patch.object(SimpleStrategy, "test_evaluate", return_value=LONG))

    def snapshot(self, n=500, seconds=1, name="A"):
        frame = self.raw.iloc[:n]
        return process(self.db, name, self.config, frame, frame.index[-1] + pd.Timedelta(seconds=seconds))

    def rows(self, table):
        return self.db.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()

    def test_entry_restart_and_exit_once(self):
        state = self.snapshot()
        position = journal.position(self.db, "A")
        self.assertGreater(position["entry"], 100.)
        self.assertAlmostEqual(state["balance"], 1000 - position["entry_fee"])
        self.assertLess(state["equity"], state["balance"])
        self.assertEqual(self.signal.call_args.args[0].index[-1], self.raw.index[498])
        self.db.close()
        self.db = journal.connect(self.path)
        self.config = session.saved_config(self.db, "A")
        self.snapshot(seconds=2)
        self.raw.loc[self.raw.index[499], "high"] = 111.
        final = self.snapshot(seconds=3)
        self.snapshot(seconds=4)
        self.assertEqual(self.signal.call_count, 1)
        self.reference.assert_called_once()
        trade, = self.rows("trades")
        self.assertEqual(trade["reason"], "target")
        self.assertAlmostEqual(final["balance"], 1000 + trade["pnl"])
        self.assertAlmostEqual(trade["fees"], sum(f["fee"] for f in self.rows("fills")))
        self.assertEqual(len(self.rows("fills")), 2)
        self.assertIsNone(journal.position(self.db, "A"))

    def test_skipped_candles_and_ambiguous_exit(self):
        self.snapshot()
        self.raw.loc[self.raw.index[501], ["low", "high"]] = [89., 111.]
        self.snapshot(504, 90)
        self.assertEqual([s["reason"] for s in self.rows("signals")],
                         ["simulated", "position_open", "position_open", "stale_signal", "stale_signal"])
        self.assertEqual(self.rows("trades")[0]["reason"], "stop")
        self.assertIsNone(journal.position(self.db, "A"))

    def test_timeout_only_on_closed_candle(self):
        self.config["RISK"]["MAX_BARS_PER_TRADE"] = 1
        self.snapshot()
        self.snapshot(seconds=200)
        self.assertEqual(journal.position(self.db, "A")["bars_open"], 0)
        self.snapshot(501, seconds=100)
        self.assertEqual(self.rows("trades")[0]["reason"], "timeout")

    def test_rollback_includes_fill_balance_and_cursor(self):
        original = self.snapshot()
        self.raw.loc[self.raw.index[499], "low"] = 85.
        with patch.object(journal, "checkpoint", side_effect=sqlite3.OperationalError("disk full")):
            with self.assertRaises(sqlite3.OperationalError):
                self.snapshot(501)
        self.assertEqual(journal.account(self.db, "A"), original)
        self.assertEqual(len(self.rows("fills")), 1)
        self.assertIsNotNone(journal.position(self.db, "A"))
        self.snapshot(501)
        self.assertEqual([f["kind"] for f in self.rows("fills")], ["entry", "exit", "entry"])

    def test_rejections_and_flat(self):
        self.signal.return_value = {"signal": None}
        self.snapshot()
        self.signal.return_value = dict(LONG, sl=105.)
        self.snapshot(501)
        self.signal.return_value = LONG
        self.config = plan(self.settings, "futures", balance=.5)
        self.snapshot(name="tiny")
        self.config = plan(self.settings, "spot", family="trend_following")
        with patch("paper.engine.entry_signals", return_value={"trend_following": pd.Series([-1] * 500)}):
            self.snapshot(name="spot")
        self.assertEqual([s["reason"] for s in self.rows("signals")],
                         ["no_signal", "invalid_levels", "risk_or_order_filters", "unsupported_side"])
        self.assertFalse(self.rows("fills"))

    def test_partial_position_survives_a_restart(self):
        self.config = plan(self.settings, "spot", family="momentum", policy="partial")
        with patch("paper.engine.entry_signals", return_value={"momentum": pd.Series([1] * 500)}):
            self.snapshot()
        self.raw.loc[self.raw.index[499], "high"] = 104.
        self.snapshot(seconds=2)
        self.snapshot(seconds=3)
        self.raw.loc[self.raw.index[499], "high"] = 108.
        state = self.snapshot(seconds=4)
        entry, partial, final = self.rows("fills")
        self.assertEqual(partial["kind"], "partial")
        self.assertAlmostEqual(entry["qty"], partial["qty"] + final["qty"])
        trade, = self.rows("trades")
        self.assertAlmostEqual(state["balance"], 1000 + trade["pnl"])
        self.assertAlmostEqual(trade["fees"], entry["fee"] + partial["fee"] + final["fee"])

    def test_reports_by_close_day_and_iso_week(self):
        self.snapshot()  # Sunday at 23:00 UTC
        self.raw.loc[self.raw.index[500], "high"] = 111.
        self.snapshot(501, seconds=100)
        sunday = reports.report(self.db, "A", date(2025, 1, 5), "daily")
        monday = reports.report(self.db, "A", date(2025, 1, 6), "daily")
        weekly = reports.report(self.db, "A", date(2025, 1, 11), "weekly")
        self.assertIn("| Count | 0 | 1 | 50 |", sunday)
        self.assertIn("1 filled", sunday)
        self.assertIn("1 rejected", monday)
        self.assertIn("position_open 1", monday)
        self.assertIn("| Count | 1 | 1 | 50 |", monday)
        self.assertIn("2025-01-06 through 2025-01-12", weekly)
        self.assertIn("| Count | 1 | 1 | 50 |", weekly)
        self.assertIn("All paper minus historical expectancy", weekly)

    def test_reject_invalid_or_changed_settings_and_bad_data(self):
        for amount in (0, -1, float("nan"), True):
            with self.assertRaises(ValueError):
                plan(self.settings, "spot", balance=amount)
        with self.assertRaises(ValueError):
            plan(self.settings, "spot", policy="dynamic")
        state = self.snapshot(seconds=2)
        with self.assertRaisesRegex(ValueError, "Out-of-order"):
            self.snapshot(seconds=1)
        with self.assertRaisesRegex(ValueError, "current candle"):
            self.snapshot(seconds=3600)
        self.config = plan(self.settings, "futures", balance=500)
        with self.assertRaisesRegex(ValueError, "Different settings"):
            self.snapshot(seconds=3)
        self.raw = self.raw.drop(self.raw.index[255])
        with self.assertRaisesRegex(ValueError, "Missing"):
            self.snapshot()
        self.assertEqual(journal.account(self.db, "A"), state)

    def test_benchmark_excludes_future_and_forced_exits(self):
        self.raw.loc[self.raw.index[490], "high"] = 111.
        self.raw.loc[self.raw.index[500], "low"] = 80.
        self.config["RISK"]["MAX_BARS_PER_TRADE"] = 100
        with patch("paper.account.HistoricalData.latest_df", return_value=self.raw):
            baseline = benchmark(self.config, self.raw.index[500], self.raw)
        self.assertEqual(baseline["end"], str(self.raw.index[500]))
        self.assertEqual(baseline["trades"], 1)
        self.assertEqual(baseline["wins"], 1)

    def test_no_history_is_explicit_and_never_uses_paper_prices(self):
        self.reference.side_effect = ValueError("No local candles")
        self.snapshot()
        result = reports.report(self.db, "A", date(2025, 1, 5), "daily")
        self.assertIn("Historical comparison unavailable", result)
        self.assertIn("No local candles", result)

    def test_break_even_only_arms_after_close(self):
        self.config = plan(self.settings, "futures", family="breakout", policy="break_even")
        with patch("paper.engine.entry_signals", return_value={"breakout": pd.Series([1] * 500)}):
            self.snapshot()
            initial = journal.position(self.db, "A")["sl"]
            self.raw.loc[self.raw.index[499], "high"] = 104.
            self.snapshot(seconds=100)
            self.assertEqual(journal.position(self.db, "A")["sl"], initial)
            self.raw.loc[self.raw.index[500], ["open", "close", "low", "high"]] = [102., 102., 101., 103.]
            self.snapshot(501)
            trade = journal.position(self.db, "A")
            self.assertAlmostEqual(trade["sl"], trade["entry"])

    def test_public_feed_paginates_and_only_requests_klines(self):
        rows = [[t.value // 1_000_000, "100", "101", "99", "100", "100", int(close), 0, 0, 0, 0, 0]
                for t, close in self.raw["close_time"].items()]
        with patch("requests.get") as get, patch("binance.client.Client") as client:
            get.return_value.json.side_effect = [rows[100:], rows[:100]]
            frame = feed.fetch(self.config)
            feed.validate(frame, self.config, self.raw.index[-1])
            self.assertEqual(len(frame), 510)
            self.assertEqual(get.call_count, 2)
            for call in get.call_args_list:
                self.assertEqual(call.args, ("https://fapi.binance.com/fapi/v1/klines",))
                self.assertFalse(call.kwargs["allow_redirects"])
                self.assertNotIn("auth", call.kwargs)
            self.assertEqual(get.call_args.kwargs["params"]["endTime"], rows[99][6])
            client.assert_not_called()

    def test_unavailable_futures_fails_without_fallback(self):
        response = requests.Response()
        response.status_code = 451
        with patch("requests.get", return_value=response) as get, redirect_stdout(io.StringIO()):
            with self.assertRaises(requests.HTTPError):
                session.run(self.db, "restricted", self.config)
        get.assert_called_once()
        self.assertFalse(self.rows("accounts"))

    def test_cli_resume_and_report_offline(self):
        args = ["--db", str(self.path)]
        path = self.path.parent / "week.md"
        with patch("paper.feed.fetch", return_value=self.raw) as fetch, \
                patch("paper.feed.utc_now", return_value=self.raw.index[-1]), \
                patch.object(SettingsManager, "load", return_value=self.settings) as load, \
                patch("engine.broker.Client") as client, redirect_stdout(io.StringIO()) as stdout:
            main(args + ["run", "--market", "futures", "--account", "B", "--balance", "1200", "--once"])
            main(args + ["resume", "--account", "B", "--once"])
            main(args + ["report", "--period", "weekly", "--account", "B", "--output", str(path)])
            main(args + ["accounts"])
            main(args + ["history", "--account", "B"])
            client.assert_not_called()
            self.assertEqual(fetch.call_count, 2)
            load.assert_called_once()
            self.assertIn("Weekly paper report", path.read_text())
            self.assertIn("simulated", stdout.getvalue())
            self.assertEqual(len(self.rows("signals")), 1)
            self.assertEqual(session.saved_config(self.db, "B")["BACKTEST"]["INITIAL_BALANCE"], 1200)

    def test_paper_menu_cannot_start_testnet(self):
        editor = Editor(SettingsManager(), self.settings)
        answers = ["13", "1", "menu", "1", "1", "1", "2", "0", "0"]
        with patch("builtins.input", side_effect=answers), patch("paper.session.run") as run, \
                patch("paper.journal.connect", return_value=journal.connect(self.path)), \
                patch("cli.menu.review_run") as testnet, redirect_stdout(io.StringIO()):
            self.assertIsNone(next_run(editor))
            testnet.assert_not_called()
            run.assert_called_once()
            self.assertEqual(run.call_args.args[2]["market"], "spot")
            self.assertTrue(run.call_args.kwargs["once"])

    def test_paper_preferences_separate_from_backtests(self):
        editor = Editor(SettingsManager(), self.settings)
        with patch("builtins.input", side_effect=["11", "1", "1375", "0", "0"]), redirect_stdout(io.StringIO()):
            editor.edit()
        self.assertEqual(editor.current.changes_from(self.settings), {"PAPER": {"INITIAL_BALANCE": 1375}})
        self.assertEqual(editor.current.BACKTEST, self.settings.BACKTEST)

    def test_fallback_reference_uses_only_closed_public_candles(self):
        self.raw.loc[self.raw.index[-1], "high"] = 120.
        self.config["RISK"]["MAX_BARS_PER_TRADE"] = 100
        with patch("paper.account.HistoricalData.latest_df", side_effect=ValueError("no archive")):
            baseline = benchmark(self.config, self.raw.index[-1], self.raw)
        self.assertEqual(baseline["source"], "public candles")
        self.assertEqual(baseline["end"], str(self.raw.index[-1]))
        self.assertEqual(baseline["trades"], 0)

    def test_poll_retries_timeout_and_candle_rollover_without_extra_decisions(self):
        frames = [requests.Timeout(), self.raw.iloc[:-1], self.raw]
        with patch("paper.feed.fetch", side_effect=frames), patch("paper.feed.utc_now", return_value=self.raw.index[-1]), \
                patch("time.sleep", side_effect=[None, None, KeyboardInterrupt]), redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                session.run(self.db, "A", self.config)
        self.assertEqual(len(self.rows("signals")), 1)
        self.assertEqual(len(self.rows("fills")), 1)
