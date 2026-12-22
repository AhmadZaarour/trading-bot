"""Worker assignment, shared risk and terminal integration without network calls."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import pandas as pd

import main
from config.settings import SettingsError, SettingsManager
from engine.engine_threader import EngineThreader
from engine.portfolio import Portfolio
from strategy.profiles import strategy_factory
from strategy.simple_strategy import SimpleStrategy


SYMBOLS = ["XRPUSDT", "BTCUSDT"]
CUSTOM = {"strategy": "adaptive_futures", "parameters": {"score_min": .73}}
ASSIGNMENTS = {
    "SYMBOL": SYMBOLS,
    "custom_profiles": {"trend": CUSTOM},
    "futures_workers": {"btcusdt": {"profile": "trend", "interval": "4h", "risk_per_trade": .005}},
}


class WorkerTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        history = patch("past_data.store.ROOT", Path(temp.name) / "data")
        history.start()
        self.addCleanup(history.stop)
        self.manager = SettingsManager(Path(temp.name))
        copyfile(SettingsManager().defaults_path, self.manager.defaults_path)

    def test_simultaneous_workers_use_distinct_profiles_intervals_and_risk(self):
        config = self.manager.load(ASSIGNMENTS).for_testnet("futures")
        barrier = threading.Barrier(3, timeout=4)

        def fetch(*args):
            barrier.wait()
            return pd.DataFrame()

        with patch("engine.engine_threader.BinanceFuturesBroker"), \
                patch("engine.engine_threader.BinanceDataProvider") as providers:
            providers.return_value.latest_df.side_effect = fetch
            supervisor = EngineThreader(config, strategy_factory(config, "futures"))
            config["futures_workers"]["BTCUSDT"]["interval"] = "1m"
            supervisor.start()
            try:
                barrier.wait()
            finally:
                supervisor.stop()
                supervisor.join(4)
        self.assertFalse(supervisor.is_alive())
        self.assertFalse(supervisor.errors)
        providers.return_value.latest_df.assert_any_call("XRPUSDT", "1h", 251)
        providers.return_value.latest_df.assert_any_call("BTCUSDT", "4h", 406)
        xrp, btc = supervisor.engines.values()
        self.assertIsInstance(xrp.strategy, SimpleStrategy)
        self.assertEqual(btc.strategy.score_min, .73)
        self.assertEqual((xrp.risk_per_trade, btc.risk_per_trade), (.02, .005))
        self.assertIs(xrp.portfolio, btc.portfolio)
        filters = {"stepSize": .001, "minQty": .001}
        btc.portfolio.reserve("BTCUSDT", 1000, 1000, 100, 98, 100, filters)
        self.assertTrue(4.99 < btc.portfolio.reservations["BTCUSDT"].risk <= 5)

    def test_invalid_assignments_fail_before_any_exchange_client(self):
        invalid = [
            {"ETHUSDT": {"profile": "simple"}},
            {"BTCUSDT": {"profile": "volume_12"}},
            {"BTCUSDT": {"profile": "missing"}},
            {"BTCUSDT": {"interval": "hourly"}},
            {"BTCUSDT": {"risk_per_trade": True}},
            {"BTCUSDT": {"risk_per_trade": float("nan")}},
            {"BTCUSDT": {"risk_per_trade": 0}},
            {"BTCUSDT": {"risk_per_trade": .021}},
            {"BTCUSDT": {"MAX_LEVERAGE": 10}},
            {"BTCUSDT": {}, " btcusdt": {}},
        ]
        with patch("engine.engine_threader.BinanceFuturesBroker") as broker, \
                patch("engine.engine_threader.BinanceDataProvider") as data:
            for mapping in invalid:
                config = dict(self.manager.defaults().to_dict(), SYMBOL=SYMBOLS, futures_workers=mapping)
                with self.subTest(mapping=mapping), self.assertRaises(SettingsError):
                    EngineThreader(config, SimpleStrategy)
            broker.assert_not_called()
            data.assert_not_called()

    def test_lookback_checks_effective_profiles(self):
        settings = self.manager.load(dict(ASSIGNMENTS, LOOKBACK=100))
        with self.assertRaisesRegex(SettingsError, "XRPUSDT"):
            settings.for_testnet("futures")
        settings = settings.with_overrides({"strategy": {"futures": "adaptive_70"}})
        settings.for_testnet("futures")
        self.assertEqual(settings.worker_plan()["XRPUSDT"].lookback, 405)
        settings = settings.with_overrides({"futures_workers": {"BTCUSDT": {"profile": "simple_corrected"}}})
        with self.assertRaisesRegex(SettingsError, "BTCUSDT"):
            settings.for_testnet("futures")

    def test_per_symbol_risk_cannot_exceed_shared_budget(self):
        risk = dict(self.manager.defaults().to_dict()["RISK"], MAX_PORTFOLIO_RISK=.022)
        book = Portfolio(risk, risk_by_symbol={"BTCUSDT": .005})
        filters = {"stepSize": .001, "minQty": .001}
        for symbol in SYMBOLS:
            self.assertGreater(book.reserve(symbol, 1000, 1000, 100, 98, 100, filters), 0)
        held = book.reservations
        self.assertLessEqual(held["XRPUSDT"].risk, 20)
        self.assertLessEqual(held["BTCUSDT"].risk, 2.01)
        self.assertLessEqual(sum(e.risk for e in held.values()), 22)
        with self.assertRaises(ValueError):
            Portfolio(risk, risk_by_symbol={"BTCUSDT": .03})

    def test_merge_inherit_and_clear_do_not_save_temporary_fields(self):
        self.manager.save(ASSIGNMENTS)
        session = self.manager.load({"futures_workers": {"BTCUSDT": {"interval": "2h"}}})
        edited = session.with_overrides({"futures_workers": {"BTCUSDT": {"profile": None}}})
        self.assertEqual(edited.worker_plan()["BTCUSDT"].profile, "simple")
        self.manager.save(edited.changes_from(session))
        self.assertEqual(self.manager.load().to_dict()["futures_workers"],
                         {"BTCUSDT": {"interval": "4h", "risk_per_trade": .005}})
        self.manager.save({"futures_workers": {"BTCUSDT": None}})
        self.assertEqual(self.manager.load().futures_workers, ())

    def test_referenced_profiles_and_symbols_cannot_be_removed(self):
        original = self.manager.save(ASSIGNMENTS)
        for changes in ({"SYMBOL": "XRPUSDT"}, {"custom_profiles": {"trend": None}}):
            with self.assertRaises(SettingsError):
                self.manager.save(changes)
        self.assertEqual(self.manager.load(), original)

    def test_spot_and_backtests_keep_market_defaults(self):
        settings = self.manager.load({"futures_workers": {"XRPUSDT": {
            "profile": "adaptive_70", "interval": "4h", "risk_per_trade": .005}}})
        for config in (settings.for_testnet("spot"), settings.for_backtest()):
            self.assertNotIn("futures_workers", config)
            self.assertEqual(config["INTERVAL"], "1h")
            self.assertEqual(config["RISK"]["RISK_PER_TRADE"], .02)
        self.assertEqual(settings.for_backtest()["strategy"]["futures"], "simple")

    def test_editor_saves_and_previews_workers_before_launch(self):
        inputs = [
            "5", "2", "xrpusdt, btcusdt", "10", "2",
            "1", "5", "2", "4h", "3", "0.5%", "0", "0",
            "7", "y", "0", "1", "1", "0", "0",
        ]
        output = StringIO()
        with patch("builtins.input", side_effect=inputs), redirect_stdout(output), patch("main.run_testnet") as run:
            main.main(manager=self.manager)
        run.assert_not_called()
        preview = output.getvalue().split("=== Binance TESTNET · Futures ===")[-1]
        self.assertRegex(preview, r"BTCUSDT +adaptive_70 +4h +Risk 0.5% +Lookback 405")
        self.assertRegex(preview, r"XRPUSDT +simple +1h +Risk 2% +Lookback 250")
        self.assertEqual(self.manager.load().to_dict()["futures_workers"], {
            "BTCUSDT": {"profile": "adaptive_70", "interval": "4h", "risk_per_trade": .005},
        })
