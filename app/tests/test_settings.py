"""Settings tests never read or write the operator's local preferences."""
from dataclasses import FrozenInstanceError
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

import main
from backtest import optimize
from backtest.runner import Backtester
from config.settings import CONFIG_DIR, SettingsError, SettingsManager


class SettingsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        history = patch("past_data.store.ROOT", Path(temp.name) / "data")
        history.start()
        self.addCleanup(history.stop)
        self.directory = Path(temp.name)
        self.manager = SettingsManager(self.directory)
        self.user = self.manager.user_path
        copyfile(CONFIG_DIR / "default.yaml", self.manager.defaults_path)

    def test_legacy_defaults_and_read_only_load(self):
        default = self.manager.defaults_path
        legacy = yaml.safe_load(default.read_text())
        del legacy["BACKTEST"]["INITIAL_BALANCE"], legacy["BACKTEST"]["LIMIT"]
        default.write_text(yaml.safe_dump(legacy))
        settings = self.manager.load()
        self.assertEqual(settings.SYMBOL, ("XRPUSDT",))
        self.assertEqual(settings.BACKTEST.INITIAL_BALANCE, 1000)
        self.assertIsNone(settings.BACKTEST.LIMIT)
        self.assertFalse(self.user.exists())
        with self.assertRaises(FrozenInstanceError):
            settings.RISK.MAX_LEVERAGE = 10

    def test_layers_merge_sections_and_replace_symbol_lists(self):
        self.user.write_text("SYMBOL: [XRPUSDT, BTCUSDT]\nRISK: {MAX_LEVERAGE: 3, MAX_POSITIONS: 1}\n")
        session = self.directory / "experiment.yaml"
        session.write_text("SYMBOL: ' ethusdt '\nRISK: {MAX_LEVERAGE: 2}\nstrategy: {spot: volume_15}\n")
        settings = self.manager.load(session)
        self.assertEqual(settings.SYMBOL, ("ETHUSDT",))
        self.assertEqual(settings.RISK.MAX_LEVERAGE, 2)
        self.assertEqual(settings.RISK.MAX_POSITIONS, 1)
        self.assertEqual(settings.RISK.RISK_PER_TRADE, .02)
        self.assertEqual(settings.strategy.spot, "volume_15")
        self.assertEqual(settings.strategy.futures, "simple")
        self.assertEqual(self.manager.load().RISK.MAX_LEVERAGE, 3)

    def test_mode_copies_are_isolated(self):
        settings = self.manager.load({"SYMBOL": ["xrpusdt", "btcusdt"]})
        futures = settings.for_testnet("futures")
        self.assertEqual(futures["SYMBOL"], ["XRPUSDT", "BTCUSDT"])
        futures["SYMBOL"].clear()
        futures["RISK"]["MAX_POSITIONS"] = 9
        self.assertEqual(settings.for_testnet("spot")["SYMBOL"], "XRPUSDT")
        self.assertEqual(settings.for_backtest()["SYMBOL"], "XRPUSDT")
        self.assertEqual(settings.RISK.MAX_POSITIONS, 2)
        self.assertEqual(len(settings.SYMBOL), 2)

    def test_save_only_changed_keys_and_reset(self):
        original = self.manager.defaults_path.read_bytes()
        self.manager.save({"RISK": {"MAX_LEVERAGE": 3}, "POLL_SECONDS": 10})
        self.manager.load({"strategy": {"futures": "adaptive_60"}})
        saved = self.manager.save({"POLL_SECONDS": 30, "SYMBOL": ["xrpusdt", "btcusdt"]})
        self.assertEqual(yaml.safe_load(self.user.read_text()), {
            "RISK": {"MAX_LEVERAGE": 3}, "SYMBOL": ["XRPUSDT", "BTCUSDT"],
        })
        self.assertEqual(SettingsManager(self.directory).load(), saved)
        self.assertEqual(self.manager.reset(), self.manager.defaults())
        self.manager.reset()
        self.assertFalse(self.user.exists())
        self.assertEqual(self.manager.defaults_path.read_bytes(), original)

    def test_cli_save_and_reset_exit_without_trading(self):
        preferences = self.directory / "input.yaml"
        preferences.write_text("POLL_SECONDS: 15\n")
        with patch("main.SettingsManager", return_value=self.manager), patch("main.main") as run, \
                patch("builtins.print"):
            main.cli(["--save-settings", str(preferences)])
            self.assertEqual(self.manager.load().POLL_SECONDS, 15)
            main.cli(["--reset-settings"])
            self.assertFalse(self.user.exists())
            run.assert_not_called()

    def test_failed_saves_preserve_last_good_settings(self):
        saved = self.manager.save({"POLL_SECONDS": 10})
        with self.assertRaises(SettingsError):
            self.manager.save({"RISK": {"RISK_PER_TRADE": 0.05}})
        with patch.object(Path, "replace", side_effect=OSError("disk error")), self.assertRaises(OSError):
            self.manager.save({"POLL_SECONDS": 5})
        self.assertEqual(self.manager.load(), saved)
        self.assertFalse(list(self.directory.glob(".user.yaml.*")))

    def test_bad_yaml_is_rejected_and_can_be_reset(self):
        for content in ("[", "null", "- 1", "RISK: {MAX_LEVERAGE: 2, MAX_LEVERAGE: 3}", "RISK: null"):
            self.user.write_text(content)
            with self.subTest(content=content), self.assertRaises(SettingsError):
                self.manager.load()
        self.assertEqual(self.manager.reset(), self.manager.defaults())
        with self.assertRaisesRegex(SettingsError, "Cannot read"):
            self.manager.load(self.directory / "missing.yaml")

    def test_reject_unknown_keys_and_invalid_values(self):
        for changes, key in [
            ({"API_KEY_TEST": "dummy"}, "API_KEY_TEST"),
            ({"RISK": {"MAX_POSTIONS": 1}}, "MAX_POSTIONS"),
            ({"RISK": {"MAX_LEVERAGE": True}}, "MAX_LEVERAGE"),
            ({"RISK": {"MAX_MARGIN_FRACTION": 1.1}}, "MAX_MARGIN_FRACTION"),
            ({"RISK": {"MAX_PORTFOLIO_RISK": .01}}, "MAX_PORTFOLIO_RISK"),
            ({"RISK": {"RISK_PER_TRADE": float("nan")}}, "RISK_PER_TRADE"),
            ({"BACKTEST": {"STEP_SIZE": 0}}, "STEP_SIZE"),
            ({"BACKTEST": {"TAKER_FEE": -1}}, "TAKER_FEE"),
            ({"BACKTEST": {"SLIPPAGE_BPS": 10000}}, "SLIPPAGE_BPS"),
            ({"BACKTEST": {"INITIAL_BALANCE": float("inf")}}, "INITIAL_BALANCE"),
            ({"BACKTEST": {"LIMIT": -1}}, "LIMIT"),
            ({"strategy": {"spot": "adaptive_60"}}, "strategy.spot"),
            ({"strategy": {"futures": "volume_12"}}, "strategy.futures"),
            ({"SYMBOL": ["xrpusdt", " XRPUSDT"]}, "Duplicate"),
            ({"INTERVAL": "hourly"}, "INTERVAL"),
            ({"POLL_SECONDS": 0}, "POLL_SECONDS"),
            ({"LOOKBACK": "250"}, "LOOKBACK"),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(SettingsError, key):
                self.manager.load(changes)

    def test_invalid_mode_fails_before_clients(self):
        with patch("main.SpotBroker") as spot, patch("main.EngineThreader") as futures:
            for choice, lookback in (("1", 1500), ("1", 206), ("2", 1000)):
                with patch("builtins.input", side_effect=["1", choice, "0", "0"]), patch("builtins.print") as output:
                    main.main(self.manager.load({"LOOKBACK": lookback}))
                    self.assertIn("LOOKBACK", str(output.call_args_list))
            spot.assert_not_called()
            futures.assert_not_called()
        for changes in ({"SYMBOL": "BTCUSDT"}, {"INTERVAL": "15m"}, {"BACKTEST": {"LIMIT": 10}}):
            settings = self.manager.load(changes)
            settings.for_testnet("futures")
            with self.assertRaises(SettingsError):
                settings.for_backtest()

    def test_both_cli_backtests_honor_saved_balance(self):
        self.manager.save({"BACKTEST": {"INITIAL_BALANCE": 2345}})
        choices = ["2", "1", "1", "2", "2", "1", "0"]  # Futures backtest, spot backtest, exit.
        with patch("main.SettingsManager", return_value=self.manager), \
                patch("builtins.input", side_effect=choices), patch.object(Backtester, "run", autospec=True) as run:
            main.main()
        self.assertEqual([call.args[0].balance for call in run.call_args_list], [2345, 2345])

    def test_optimizer_uses_saved_and_temporary_settings(self):
        self.manager.save({"SYMBOL": ["XRPUSDT", "BTCUSDT"], "BACKTEST": {"TAKER_FEE": .001}})
        session = self.directory / "session.yaml"
        session.write_text("BACKTEST: {INITIAL_BALANCE: 2500}\n")
        output = self.directory / "results.md"
        args = ["optimize", "--overrides", str(session), "--output", str(output)]
        with patch("sys.argv", args), patch.object(optimize, "SettingsManager", return_value=self.manager), \
                patch.object(optimize, "compare", return_value=({}, {})) as compare, patch("builtins.print"):
            optimize.main()
        config = compare.call_args.args[0]
        self.assertEqual(config["SYMBOL"], "XRPUSDT")
        self.assertEqual(config["BACKTEST"]["TAKER_FEE"], .001)
        self.assertEqual(config["BACKTEST"]["INITIAL_BALANCE"], 2500)
        self.assertIn("2,500 USDT", output.read_text())
        self.assertEqual(self.manager.load().BACKTEST.INITIAL_BALANCE, 1000)
