"""Exercise real futures workers with offline data and broker doubles."""

import signal
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import pandas as pd
import yaml

import main
from config.settings import Settings
from engine.engine_threader import EngineThreader, configured_symbols
from strategy.simple_strategy import SimpleStrategy


APP = Path(__file__).resolve().parents[1]
SYMBOLS = ["XRPUSDT", "BTCUSDT"]


class ThreaderTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((APP / "config/default.yaml").read_text())
        self.config.update(SYMBOL=SYMBOLS, POLL_SECONDS=60)
        self.brokers = [Mock(), Mock()]
        self.providers = [Mock(), Mock()]
        self.broker_factory = self.patch_factory("BinanceFuturesBroker", self.brokers)
        self.data_factory = self.patch_factory("BinanceDataProvider", self.providers)

    def patch_factory(self, name, instances):
        replacement = patch("engine.engine_threader." + name, side_effect=instances)
        self.addCleanup(replacement.stop)
        return replacement.start()

    def test_symbol_normalization(self):
        self.assertEqual(configured_symbols(" xrpusdt "), ("XRPUSDT",))
        self.assertEqual(configured_symbols([" xrpusdt", "btcusdt "]), tuple(SYMBOLS))
        for value in (None, [], "", ["XRPUSDT", " xrpusdt"], [123], "A,B", "BTCUSDC"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                EngineThreader(dict(self.config, SYMBOL=value), SimpleStrategy)
        self.broker_factory.assert_not_called()

    def test_two_concurrent_workers_have_isolated_state_and_stop_promptly(self):
        supervisor = EngineThreader(self.config, SimpleStrategy)
        rendezvous = threading.Barrier(3, timeout=4)

        def fetch(*args):
            rendezvous.wait()
            return pd.DataFrame()

        for provider in self.providers:
            provider.latest_df.side_effect = fetch
        supervisor.start()
        try:
            rendezvous.wait()
        finally:
            supervisor.stop()
            supervisor.stop()
            supervisor.join(4)
        self.assertFalse(supervisor.is_alive())
        self.assertFalse(supervisor.errors)
        self.assertEqual(self.broker_factory.call_args_list, [call(testnet=True)] * 2)
        self.assertEqual(self.data_factory.call_args_list, [call(testnet=True)] * 2)
        first, second = supervisor.engines.values()
        self.assertIsNot(first.strategy, second.strategy)
        self.assertIsNot(first.risk, second.risk)
        self.assertIs(first.portfolio, second.portfolio)
        for i, symbol in enumerate(SYMBOLS):
            engine = supervisor.engines[symbol]
            self.assertIs(engine.risk.broker, self.brokers[i])
            self.assertIs(engine.broker, self.brokers[i])
            self.assertIs(engine.data, self.providers[i])
            self.assertEqual(engine.poll_seconds, 60)
            self.assertEqual(engine.max_leverage, self.config["RISK"]["MAX_LEVERAGE"])
            self.assertEqual(engine.risk_per_trade, self.config["RISK"]["RISK_PER_TRADE"])
            self.assertEqual(engine.max_bars_per_trade, self.config["RISK"]["MAX_BARS_PER_TRADE"])
            self.providers[i].latest_df.assert_called_once_with(symbol, "1h", 251)
            self.brokers[i].check_entry.assert_called_once_with(symbol)
            self.brokers[i].client.close_connection.assert_called_once()
            self.providers[i].client.close_connection.assert_called_once()
            self.assertFalse(supervisor.workers[symbol].is_alive())
            self.assertTrue(engine.stop_event.is_set())

    def test_preflight_failure_never_starts_workers(self):
        self.brokers[1].check_entry.side_effect = RuntimeError("existing position")
        supervisor = EngineThreader(self.config, SimpleStrategy)
        with self.assertRaisesRegex(RuntimeError, "existing position"):
            supervisor.run()
        self.assertFalse(supervisor.workers)
        self.providers[0].latest_df.assert_not_called()
        for broker in self.brokers:
            broker.client.close_connection.assert_called_once()
            broker.close_all_positions.assert_not_called()
        self.providers[0].client.close_connection.assert_called_once()

    def test_stop_during_startup_has_no_trading_side_effects(self):
        supervisor = EngineThreader(self.config, SimpleStrategy)
        self.brokers[0].check_entry.side_effect = lambda symbol: supervisor.stop()
        supervisor.run()
        self.assertFalse(supervisor.workers)
        self.broker_factory.assert_called_once()
        self.brokers[0].market_order.assert_not_called()
        self.brokers[0].client.close_connection.assert_called_once()

    def test_failed_second_thread_start_releases_first_without_polling(self):
        supervisor = EngineThreader(self.config, SimpleStrategy)
        start = threading.Thread.start

        def fail_second(thread):
            if thread.name == "futures-BTCUSDT":
                raise RuntimeError("cannot start thread")
            start(thread)

        with patch.object(threading.Thread, "start", fail_second):
            with self.assertRaisesRegex(RuntimeError, "cannot start thread"):
                supervisor.run()
        self.assertFalse(supervisor.workers["XRPUSDT"].is_alive())
        self.providers[0].latest_df.assert_not_called()

    def test_worker_failure_closes_sibling_trade_before_propagating(self):
        protected = threading.Event()
        candles = pd.read_csv(APP / "past_data/futures_3y.csv", nrows=251, index_col="open_time")
        self.providers[0].latest_df.return_value = candles
        broker = self.brokers[0]
        broker.get_filters.return_value = {"stepSize": 1, "tickSize": 0.1, "minQty": 1}
        broker.round_tick.side_effect = lambda value, tick: value
        broker.round_step.return_value = 5
        broker.get_funds.return_value = (1000, 1000)
        broker.market_order.return_value = {"status": "FILLED", "executedQty": "5", "avgPrice": "100"}
        broker.place_exit_orders.side_effect = lambda *args: protected.set()

        def fail_after_entry(*args):
            if not protected.wait(4):
                raise AssertionError("first worker did not enter")
            raise RuntimeError("candle failure")

        self.providers[1].latest_df.side_effect = fail_after_entry
        supervisor = EngineThreader(self.config, SimpleStrategy)
        with patch.object(SimpleStrategy, "evaluate", return_value={
            "signal": "long", "entry": 100, "sl": 99, "tp": 102,
        }), self.assertLogs("engine.engine_threader", level="ERROR"):
            with self.assertRaisesRegex(RuntimeError, "BTCUSDT") as error:
                supervisor.run()
        self.assertEqual(str(error.exception.__cause__), "candle failure")
        self.assertEqual(list(supervisor.errors), ["BTCUSDT"])
        broker.market_order.assert_called_once_with("XRPUSDT", "BUY", 5)
        broker.close_all_positions.assert_called_once_with("XRPUSDT")
        self.brokers[1].close_all_positions.assert_not_called()
        self.assertIsNone(supervisor.engines["XRPUSDT"].open_trade)
        self.assertEqual(supervisor.portfolio.reservations, {})
        self.assertTrue(all(not worker.is_alive() for worker in supervisor.workers.values()))

    def test_cli_uses_entire_list_and_restores_signal_handlers(self):
        previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}

        def interrupt(supervisor):
            self.assertEqual(supervisor.symbols, tuple(SYMBOLS))
            for sig in previous:
                signal.getsignal(sig)(sig, None)
                self.assertTrue(supervisor.stop_event.is_set())

        with patch("builtins.input", side_effect=["1", "1", "1"]), \
                patch.object(EngineThreader, "run", autospec=True, side_effect=interrupt) as run:
            main.main(Settings.from_dict(self.config))
        run.assert_called_once()
        for sig, original in previous.items():
            self.assertIs(signal.getsignal(sig), original)

    def test_cli_single_symbol_starts_one_worker(self):
        self.config["SYMBOL"] = "XRPUSDT"

        def interrupt(*args):
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            return pd.DataFrame()

        self.providers[0].latest_df.side_effect = interrupt
        with patch("builtins.input", side_effect=["1", "1", "1"]):
            main.main(Settings.from_dict(self.config))
        self.broker_factory.assert_called_once_with(testnet=True)
        self.providers[0].latest_df.assert_called_once_with("XRPUSDT", "1h", 251)
