"""Offline futures lifecycle tests using the real engine, risk manager and broker."""
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from binance.client import Client
from binance.exceptions import BinanceAPIException

from engine.broker import BinanceFuturesBroker
from engine.engine import Engine
from engine.risk import RiskManager


SYMBOL = "XRPUSDT"
CSV = Path(__file__).resolve().parents[1] / "past_data" / "futures_3y.csv"


def position(amount):
    return [{"positionSide": "BOTH", "positionAmt": str(amount), "entryPrice": "100"}]


def exit_order(kind, order_id):
    return {"clientAlgoId": f"tb-test-{order_id}", "algoId": order_id,
            "orderType": kind, "algoStatus": "NEW"}


SL = exit_order("STOP_MARKET", 1)
TP = exit_order("TAKE_PROFIT_MARKET", 2)


class FuturesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candles = pd.read_csv(CSV, index_col="open_time", parse_dates=True, nrows=252)

    def setUp(self):
        self.client = c = Mock(spec=Client)
        with patch("engine.broker.Client", return_value=c), patch("engine.broker.load_dotenv"):
            self.broker = BinanceFuturesBroker()
        self.broker._exit_prefix = "tb-test-"
        c.futures_get_position_mode.return_value = {"dualSidePosition": False}
        c.futures_position_information.return_value = []
        c.futures_get_open_orders.return_value = []
        c.futures_get_open_algo_orders.return_value = []
        c.futures_account_balance.return_value = [
            {"asset": "USDT", "availableBalance": "1000", "balance": "9000"}
        ]
        c.futures_exchange_info.return_value = {"symbols": [{"symbol": SYMBOL, "filters": [
            {"filterType": "LOT_SIZE", "stepSize": "0.1", "minQty": "0.1"},
            {"filterType": "MARKET_LOT_SIZE", "stepSize": "0.1", "minQty": "0.1"},
            {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
        ]}]}
        c.futures_create_order.return_value = {"status": "FILLED", "executedQty": "18.1",
                                               "avgPrice": "100.1"}
        c.futures_create_algo_order.return_value = {"algoStatus": "NEW"}
        self.strategy = Mock()
        self.strategy.evaluate.return_value = {"signal": "long", "entry": 100, "sl": 99, "tp": 102}
        self.data = Mock()
        self.data.latest_df.return_value = self.candles.iloc[:251]
        self.engine = Engine(self.data, self.broker, RiskManager(self.broker), self.strategy,
                             SYMBOL, "1h", 250, 5, 0.02, 1, 30)

    def test_margin_retry_protects_actual_fill(self):
        c = self.client
        rejected = BinanceAPIException(None, 400, '{"code":-2019,"msg":"insufficient margin"}')
        c.futures_create_order.side_effect = [
            rejected, {"status": "FILLED", "executedQty": "14.4", "avgPrice": "100.3"}]
        self.engine._poll()
        orders = [call.kwargs for call in c.futures_create_order.call_args_list]
        self.assertEqual([o["quantity"] for o in orders], ["18.1", "14.4"])
        self.assertEqual(orders[0]["newOrderRespType"], "RESULT")
        self.assertEqual(self.engine.open_trade["entry"], 100.3)
        exits = [call.kwargs for call in c.futures_create_algo_order.call_args_list]
        self.assertEqual([o["type"] for o in exits], ["STOP_MARKET", "TAKE_PROFIT_MARKET"])
        for order in exits:
            self.assertEqual(order["quantity"], "14.4")
            self.assertEqual(order["side"], "SELL")
            self.assertEqual(order["reduceOnly"], "true")
            self.assertTrue(order["clientAlgoId"].startswith("tb-"))

    def test_lost_response_queries_same_order_without_resubmission(self):
        c = self.client
        c.futures_create_order.side_effect = TimeoutError()
        c.futures_get_order.return_value = {"status": "FILLED", "executedQty": "18.1",
                                            "avgPrice": "100.1"}
        self.engine._poll()
        c.futures_create_order.assert_called_once()
        order_id = c.futures_create_order.call_args.kwargs["newClientOrderId"]
        c.futures_get_order.assert_called_once_with(symbol=SYMBOL, origClientOrderId=order_id)
        self.assertEqual(c.futures_create_algo_order.call_count, 2)

    def test_unresolved_entry_stops_and_reduces_detected_position(self):
        c = self.client
        c.futures_create_order.side_effect = [TimeoutError(), {}]
        c.futures_get_order.side_effect = TimeoutError()
        c.futures_position_information.side_effect = [[], position(5), []]
        with self.assertRaisesRegex(RuntimeError, "unresolved entry"):
            self.engine.run()
        self.assertEqual(c.futures_create_order.call_count, 2)
        self.assertEqual(c.futures_create_order.call_args.kwargs["reduceOnly"], "true")
        self.assertTrue(self.engine.stop_event.is_set())

    def test_rejected_take_profit_flattens_before_canceling_stop(self):
        c = self.client
        c.futures_create_algo_order.side_effect = [{"algoStatus": "NEW"}, RuntimeError("rejected")]
        c.futures_position_information.side_effect = [[], position(18.1), []]
        c.futures_get_open_algo_orders.side_effect = [[], [SL], []]
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            self.engine.run()
        self.assertIsNone(self.engine.open_trade)
        self.assertEqual(c.futures_create_order.call_args.kwargs["side"], "SELL")
        self.assertEqual(c.futures_create_order.call_args.kwargs["reduceOnly"], "true")
        c.futures_cancel_algo_order.assert_called_once_with(symbol=SYMBOL, algoId=1)
        actions = [call[0] for call in c.method_calls]
        self.assertLess(max(i for i, name in enumerate(actions) if name == "futures_position_information"),
                        actions.index("futures_cancel_algo_order"))

    def test_incomplete_close_preserves_protection_and_trade(self):
        self.engine.open_trade = {"bars_open": 0}
        self.client.futures_position_information.return_value = position(-4)
        self.engine.stop()
        with patch("engine.engine.time.sleep"), self.assertLogs("engine.engine", level="CRITICAL"):
            with self.assertRaisesRegex(RuntimeError, "still has an open position"):
                self.engine.run()
        self.assertIsNotNone(self.engine.open_trade)
        self.assertEqual(self.client.futures_create_order.call_count, 3)
        self.client.futures_create_order.assert_called_with(
            symbol=SYMBOL, type="MARKET", side="BUY", quantity="4.0",
            reduceOnly="true", newOrderRespType="RESULT")
        self.client.futures_cancel_algo_order.assert_not_called()

    def test_flat_cleanup_preserves_unrelated_orders(self):
        self.engine.open_trade = {"bars_open": 0}
        other = dict(TP, clientAlgoId="tb-another-run")
        self.client.futures_get_open_algo_orders.side_effect = [[SL, other], [other]]
        self.engine._poll()
        self.client.futures_cancel_algo_order.assert_called_once_with(symbol=SYMBOL, algoId=1)
        self.client.futures_cancel_all_open_orders.assert_not_called()
        self.client.futures_create_order.assert_not_called()
        self.assertIsNone(self.engine.open_trade)

    def test_new_closed_candle_triggers_time_exit_once(self):
        self.engine._poll()
        self.client.futures_position_information.side_effect = [
            position(18.1), position(18.1), position(18.1), []]
        self.client.futures_get_open_algo_orders.side_effect = [[SL, TP], [SL, TP], [SL, TP], []]
        self.engine._poll()
        self.assertEqual(self.engine.open_trade["bars_open"], 0)
        self.data.latest_df.return_value = self.candles.iloc[1:]
        self.engine._poll()
        self.assertIsNone(self.engine.open_trade)
        self.assertEqual(self.client.futures_create_order.call_count, 2)
        self.assertEqual(self.client.futures_cancel_algo_order.call_count, 2)
        self.strategy.evaluate.assert_called_once()

    def test_unfinished_candle_is_excluded(self):
        self.strategy.evaluate.return_value = {"signal": None}
        cutoff = int(self.candles.iloc[250]["close_time"]) - 1
        with patch("engine.engine.time.time_ns", return_value=cutoff * 1_000_000):
            self.engine._poll()
            self.engine._poll()
        self.strategy.evaluate.assert_called_once()
        self.assertEqual(self.strategy.evaluate.call_args.args[0].index[-1], self.candles.index[249])

    def test_stop_during_entry_waits_for_worker_and_closes_short(self):
        entered = threading.Event()
        release = threading.Event()
        self.strategy.evaluate.return_value = {"signal": "short", "entry": 100, "sl": 101, "tp": 98}
        self.client.futures_position_information.side_effect = [[], position(-18.1), []]
        self.client.futures_get_open_algo_orders.side_effect = [[], [SL, TP], []]

        def submit(**params):
            if not params.get("reduceOnly"):
                entered.set()
                release.wait(3)
            return {"status": "FILLED", "executedQty": "18.1", "avgPrice": "100"}

        self.client.futures_create_order.side_effect = submit
        with patch("threading.excepthook") as errors:
            worker = threading.Thread(target=self.engine.run, daemon=True)
            worker.start()
            try:
                self.assertTrue(entered.wait(3))
                self.engine.stop()
                self.assertEqual(self.client.futures_create_order.call_count, 1)
            finally:
                release.set()
                worker.join(3)
            self.assertFalse(worker.is_alive())
            errors.assert_not_called()
        self.assertEqual(self.client.futures_create_order.call_args.kwargs["side"], "BUY")
        self.assertEqual(self.client.futures_create_order.call_args.kwargs["reduceOnly"], "true")
        self.assertEqual(self.client.futures_create_algo_order.call_args.kwargs["side"], "BUY")
        self.assertIsNone(self.engine.open_trade)
        self.data.latest_df.assert_called_once()

    def test_existing_position_is_never_adopted_or_closed(self):
        self.client.futures_position_information.return_value = position(5)
        with self.assertRaisesRegex(RuntimeError, "already has"):
            self.engine.run()
        self.client.futures_create_order.assert_not_called()
        self.client.futures_cancel_algo_order.assert_not_called()

    def test_hedge_mode_blocks_entry(self):
        self.client.futures_get_position_mode.return_value = {"dualSidePosition": True}
        with self.assertRaisesRegex(RuntimeError, "Hedge mode"):
            self.engine.run()
        self.client.futures_create_order.assert_not_called()

    def test_missing_stop_triggers_close_without_waiting_for_candle(self):
        self.engine.open_trade = {"bars_open": 0}
        c = self.client
        c.futures_position_information.side_effect = [position(4), position(4), []]
        c.futures_get_open_algo_orders.side_effect = [[TP], [TP], []]
        with self.assertRaisesRegex(RuntimeError, "incomplete protection"):
            self.engine.run()
        self.data.latest_df.assert_not_called()
        c.futures_create_order.assert_called_once_with(
            symbol=SYMBOL, side="SELL", quantity="4.0", reduceOnly="true",
            newOrderRespType="RESULT", type="MARKET")
        c.futures_cancel_algo_order.assert_called_once_with(symbol=SYMBOL, algoId=2)

    def test_partial_close_retries_remaining_amount_only(self):
        self.engine.open_trade = {"bars_open": 0}
        self.engine.stop()
        c = self.client
        c.futures_position_information.side_effect = [position(5), position(2), position(2), []]
        with patch("engine.engine.time.sleep"), self.assertLogs("engine.engine", level="WARNING"):
            self.engine.run()
        self.assertEqual([call.kwargs["quantity"] for call in c.futures_create_order.call_args_list],
                         ["5.0", "2.0"])
        self.assertIsNone(self.engine.open_trade)

    def test_leverage_error_aborts_before_submission(self):
        self.client.futures_change_leverage.side_effect = RuntimeError("leverage rejected")
        with self.assertRaisesRegex(RuntimeError, "leverage rejected"):
            self.engine.run()
        self.client.futures_create_order.assert_not_called()

    def test_stop_while_fetching_does_not_start_entry(self):
        def fetch(*args):
            self.engine.stop()
            return self.candles

        self.data.latest_df.side_effect = fetch
        self.engine.run()
        self.strategy.evaluate.assert_not_called()
        self.client.futures_create_order.assert_not_called()

    def test_sdk_routes_market_and_conditional_orders(self):
        # Exercise the installed SDK with its HTTP transport replaced.
        sdk = Client(ping=False, testnet=True)
        self.addCleanup(sdk.close_connection)
        self.broker.client = sdk
        with patch.object(sdk, "_request") as http:
            http.return_value = {"algoStatus": "NEW"}
            self.broker.market_order(SYMBOL, "BUY", 0.000001)
            self.broker.place_exit_orders(SYMBOL, "BUY", 0.000001, 99, 102)
            entry, stop, target = http.call_args_list
            self.assertTrue(entry.args[1].endswith("/fapi/v1/order"))
            self.assertEqual(entry.kwargs["data"]["quantity"], "0.000001")
            for call, trigger in [(stop, "99"), (target, "102")]:
                self.assertTrue(call.args[1].endswith("/fapi/v1/algoOrder"))
                params = call.kwargs["data"]
                self.assertEqual(params["triggerPrice"], trigger)
                self.assertEqual(params["reduceOnly"], "true")
                self.assertLessEqual(len(params["clientAlgoId"]), 36)
