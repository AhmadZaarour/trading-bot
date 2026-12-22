"""Scripted terminal sessions with isolated preferences and no exchange traffic."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import yaml

import main
from config.settings import CONFIG_DIR, SettingsManager


class MenuTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        history = patch("past_data.store.ROOT", Path(temp.name) / "data")
        history.start()
        self.addCleanup(history.stop)
        self.directory = Path(temp.name)
        self.manager = SettingsManager(self.directory)
        copyfile(CONFIG_DIR / "default.yaml", self.manager.defaults_path)

    def session(self, *answers, overrides=None):
        output = StringIO()
        with redirect_stdout(output), patch("builtins.input", side_effect=answers):
            main.main(self.manager.load(overrides), self.manager)
        return output.getvalue()

    def test_manage_history_checks_offline_and_requires_confirmation_to_update(self):
        with patch("cli.menu.manage", return_value=True) as manage:
            self.session("10", "1", "3", "", "", "", "", "n", "0")
            manage.assert_not_called()
            self.session("10", "2", "3", "BTCUSDT, ETHUSDT", "15m, 4h", "2024-01-01", "2024-02-01", "0")
            items, start, end = manage.call_args.args
            self.assertEqual(len(items), 8)
            self.assertEqual(end - start, pd.Timedelta(days=31))
            self.assertTrue(manage.call_args.kwargs["check"])
            self.session("10", "1", "2", "", "", "", "", "y", "0")
            self.assertFalse(manage.call_args.kwargs["check"])
            item, = manage.call_args.args[0]
            self.assertEqual((item.market, item.symbol, item.interval), ("spot", "XRPUSDT", "1h"))

    def test_cancel_or_interrupt_cannot_start_trading(self):
        with patch("main.EngineThreader") as futures, patch("main.SpotBroker") as spot, \
                patch("main.SpotDataProvider") as data:
            log = self.session("bad", "1", "1", "0", "1", "2", "0", "0")
            self.assertIn("Enter a number", log)
            self.assertIn("Binance TESTNET", log)
            self.session("1", "1", EOFError)
            self.session("1", "2", KeyboardInterrupt)
        futures.assert_not_called()
        spot.assert_not_called()
        data.assert_not_called()

    def test_session_edits_reach_futures_after_review(self):
        with patch("main.EngineThreader") as supervisor:
            log = self.session(
                "5", "2", "xrpusdt, btcusdt", "3", "1", "1.25%", "4", "3", "0", "0",
                "4", "1", "4", "0", "1", "1", "1",
            )
        config, factory = supervisor.call_args.args
        self.assertEqual(config["SYMBOL"], ["XRPUSDT", "BTCUSDT"])
        self.assertEqual(config["RISK"]["RISK_PER_TRADE"], .0125)
        self.assertEqual(config["RISK"]["MAX_LEVERAGE"], 3)
        self.assertEqual(factory().score_min, .70)
        self.assertIn("adaptive_70", log)
        self.assertIn("Lookback 405", log)
        supervisor.return_value.run.assert_called_once()
        self.assertFalse(self.manager.user_path.exists())

    def test_spot_review_edit_updates_single_worker(self):
        with patch("main.SpotBroker") as broker, patch("main.SpotDataProvider"), patch("main.SpotEngine") as engine:
            self.session("1", "2", "2", "6", "2", "4", "0", "4", "2", "15", "0", "0", "1",
                         overrides={"SYMBOL": ["XRPUSDT", "ETHUSDT"]})
        broker.assert_called_once_with(testnet=True)
        self.assertEqual(engine.call_args.kwargs["symbol"], "XRPUSDT")
        self.assertEqual(engine.call_args.kwargs["poll_seconds"], 15)
        self.assertEqual(engine.call_args.args[2].vol_mult, 1.8)
        engine.return_value.run.assert_called_once()

    def test_repair_invalid_run_and_start_backtest(self):
        with patch("main.run_backtest") as run:
            log = self.session("2", "1", "1", "1", "1h", "5", "1", "2000", "3", "0.04",
                               "2", "1200", "0", "0", "1", "0", "y", overrides={"INTERVAL": "4h"})
        self.assertIn("Cannot start", log)
        self.assertIn("2,000.00 USDT", log)
        market, config = run.call_args.args
        self.assertEqual((market, config["INTERVAL"]), ("futures", "1h"))
        self.assertEqual(config["BACKTEST"]["INITIAL_BALANCE"], 2000)
        self.assertEqual(config["BACKTEST"]["LIMIT"], 1200)
        self.assertEqual(config["BACKTEST"]["TAKER_FEE"], .0004)
        self.assertFalse(self.manager.user_path.exists())

    def test_invalid_entries_and_cancel_preserve_previous_settings(self):
        log = self.session("5", "2", "BTCUSDT, btcusdt", "1", "1hour", "3", "1", "6",
                           "4", "1.5", "1", "", "0", "5", "1", "nan", "0", "0", "7", "0")
        self.assertIn("Duplicate symbol", log)
        self.assertIn("INTERVAL must", log)
        self.assertIn("cannot exceed", log)
        self.assertIn("valid number", log)
        self.assertIn("finite number", log)
        self.assertIn("XRPUSDT", log)
        self.assertNotIn("Trading bot · unsaved edits", log)
        self.assertFalse(self.manager.user_path.exists())

    def test_save_preserves_previous_preferences_and_excludes_file_overrides(self):
        self.manager.save({"POLL_SECONDS": 20})
        session = self.directory / "temporary.yaml"
        session.write_text("RISK: {MAX_LEVERAGE: 3}\nBACKTEST: {LIMIT: 600}\n")
        log = self.session("5", "3", "1", "1", "0", "7", "n", "7", "y", "0", "7", "0",
                           overrides=session)
        self.assertIn("Saved menu edits", log)
        self.assertEqual(yaml.safe_load(self.manager.user_path.read_text()), {
            "POLL_SECONDS": 20, "RISK": {"RISK_PER_TRADE": .01},
        })

    def test_reset_and_discard_require_confirmation(self):
        self.manager.save({"POLL_SECONDS": 20})
        self.session("5", "1", "4h", "8", "n", "9", "y", "0", "0")
        self.assertEqual(self.manager.load().POLL_SECONDS, 20)
        self.session("5", "8", "y", "0", "0")
        self.assertFalse(self.manager.user_path.exists())

    def test_failed_save_retains_edits_and_allows_retry(self):
        with patch.object(self.manager, "save", side_effect=OSError("full")):
            log = self.session("5", "1", "4h", "7", "y", "0", "0", "n", "7", "0", "y")
        self.assertIn("Save failed", log)
        self.assertIn("4h", log.split("Current configuration")[-1])
        self.assertFalse(self.manager.user_path.exists())

    def test_comparison_uses_active_settings_without_saving(self):
        with patch("cli.menu.run_comparison", return_value="study results") as compare:
            log = self.session("3", "n", "5", "5", "1", "3000", "0", "0", "3", "y", "0", "y")
        compare.assert_called_once()
        self.assertEqual(compare.call_args.args[0]["BACKTEST"]["INITIAL_BALANCE"], 3000)
        self.assertIn("study results", log)
        self.assertFalse(self.manager.user_path.exists())

    def test_download_uses_active_market_and_never_overwrites(self):
        path = self.directory / "candles.csv"
        frame = pd.DataFrame({"close": [1.5]})
        with patch("cli.menu.fetch_history", return_value=frame) as fetch:
            log = self.session("6", "2", str(path), "n", "6", "2", str(path), "y",
                               "6", "1", str(path), "0", overrides={"SYMBOL": "BTCUSDT", "INTERVAL": "4h"})
        fetch.assert_called_once_with("spot", "BTCUSDT", "4h")
        self.assertIn("Existing files are preserved", log)
        self.assertIn("1.5", path.read_text())
