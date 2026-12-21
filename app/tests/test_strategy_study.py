"""Offline strategy selection, period boundaries and testnet signal integration."""
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import yaml
from binance.client import Client
from binance.exceptions import BinanceAPIException

from backtest.offline import SimulationBroker
from backtest.optimize import compare, select
from backtest.runner import Backtester
from engine.engine import Engine
from engine.risk import RiskManager
from engine.spot_broker import SpotBroker
from engine.spot_engine import SpotEngine
from strategy.profiles import DEFAULTS, PROFILES, strategy_factory


APP = Path(__file__).resolve().parents[1]


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((APP / "config/default.yaml").read_text())

    def test_selection_ignores_holdout_and_low_trade_counts(self):
        def metrics(ret, trades=35):
            return {"return": ret, "drawdown": 0.1, "trades": trades}

        rows = {
            "balanced": {"train": metrics(.1), "validation": metrics(.1), "holdout": metrics(-.9)},
            "unstable": {"train": metrics(.5), "validation": metrics(.01), "holdout": metrics(.8)},
            "rare": {"train": metrics(.6), "validation": metrics(.6, 9)},
        }
        self.assertEqual(select(rows), "balanced")
        self.assertIsNone(select({"rare": rows["rare"]}))

    def test_only_frozen_winner_and_baseline_get_final_periods(self):
        batches = []

        def run_jobs(fn, jobs):
            batches.append(jobs)
            return [{"return": float(name in ("adaptive_70", "volume_15")),
                     "drawdown": .1, "trades": 50} for _, _, name, _ in jobs]

        rows, selected = compare(self.config, run_jobs)
        self.assertEqual(selected, {"spot": "volume_15", "futures": "adaptive_70"})
        self.assertEqual({j[3] for j in batches[0]}, {"train", "validation"})
        self.assertEqual({j[3] for j in batches[1]}, {"holdout", "double_cost"})
        for market, profiles in rows.items():
            final = {name for name, result in profiles.items() if "holdout" in result}
            self.assertEqual(final, {selected[market], DEFAULTS[market]})

    def test_period_warmup_start_and_exclusive_end(self):
        raw = pd.read_csv(APP / "past_data/futures_3y.csv", parse_dates=["open_time"],
                          index_col="open_time", nrows=550)
        data = Mock()
        data.latest_df.return_value = raw
        seen = []

        def signal(frame, i):
            seen.append(frame.index[-1])
            entry = frame.iloc[i]["close"]
            return {"signal": "long", "entry": entry, "sl": entry / 2, "tp": entry * 2}

        strategy = Mock()
        strategy.test_evaluate.side_effect = signal
        broker = SimulationBroker(self.config)
        tester = Backtester(RiskManager(broker), broker, strategy, data, self.config)
        trades, equity = tester.simulate(start=raw.index[500], end=raw.index[510], verbose=False)
        self.assertEqual(seen, [raw.index[500]])
        self.assertEqual(len(equity), 11)
        self.assertEqual(trades[0]["entry_time"], raw.index[501])
        self.assertEqual(trades[0]["exit_time"], raw.index[509])
        self.assertEqual(trades[0]["exit_reason"], "end_of_data")
        self.assertFalse(tester.portfolio.reservations)

    def test_profile_factories_and_invalid_settings(self):
        for market, profiles in PROFILES.items():
            for name, expected in profiles.items():
                factory = strategy_factory({"strategy": {market: name}}, market)
                self.assertIs(factory, expected)
                self.assertIsNot(factory(), factory())
        with self.assertRaises(ValueError):
            strategy_factory({"strategy": {"spot": "simple"}}, "spot")

    def test_corrected_profile_preserves_candle_and_level_order(self):
        frame = pd.DataFrame({"close": [90, 95, 100], "rsi": 60, "ema_20": 95,
                              "volume_sma_20": 1, "atr": 2})
        with patch("strategy.simple_strategy.is_fib_bounce", return_value=True), \
                patch("strategy.simple_strategy.get_bullish_indicators", return_value=(True, {}, [89])) as bull, \
                patch("strategy.simple_strategy.get_bearish_indicators", return_value=(False, {}, [109])), \
                patch("strategy.simple_strategy.dynamic_tp_sl", return_value=(110, 90, 90, 110)) as levels:
            trade = PROFILES["futures"]["simple_corrected"]().evaluate(frame)
        self.assertEqual(trade["signal"], "long")
        self.assertEqual([row.name for row in bull.call_args.args[2:4]], [0, 1])
        levels.assert_called_once_with(100, [109], [89], 2)

    def test_adaptive_futures_receives_enough_prepared_history(self):
        strategy = PROFILES["futures"]["adaptive_70"]()
        data = Mock()
        data.latest_df.return_value = pd.read_csv(APP / "past_data/futures_3y.csv", nrows=406)
        engine = Engine(data, None, None, strategy, "XRPUSDT", "1h", 250, 5, .02, 20, 30)
        with patch.object(strategy, "evaluate", return_value={"signal": None}) as evaluate:
            engine._poll()
        data.latest_df.assert_called_once_with("XRPUSDT", "1h", 406)
        self.assertEqual(len(evaluate.call_args.args[0]), 206)


class SpotSignalTests(unittest.TestCase):
    def setUp(self):
        client = self.client = Mock(spec=Client)
        with patch("engine.spot_broker.Client", return_value=client), patch("engine.spot_broker.load_dotenv"):
            broker = SpotBroker(testnet=True)
        client.get_symbol_info.return_value = {
            "baseAsset": "XRP", "quoteAsset": "USDT", "filters": [
                {"filterType": "LOT_SIZE", "minQty": "0.1", "stepSize": "0.1"},
                {"filterType": "PRICE_FILTER", "tickSize": "0.01"}]}
        client.get_asset_balance.side_effect = lambda asset: {
            "free": "1000" if asset == "USDT" else "0", "locked": "0"}
        client.get_open_orders.return_value = []
        client.create_order.return_value = {
            "executedQty": "9.9", "cummulativeQuoteQty": "990",
            "fills": [{"commissionAsset": "XRP", "commission": "0.0099"}]}
        client.create_oco_order.return_value = {"orderListId": 123}
        self.data = Mock()
        frame = pd.read_csv(APP / "past_data/spot_3y.csv", nrows=406)
        frame.loc[405, "close_time"] = 4102444800000
        self.data.latest_df.return_value = frame
        strategy = PROFILES["spot"]["volume_12"]()
        strategy.evaluate = Mock(return_value={"signal": "long", "entry": 100, "sl": 99, "tp": 104})
        self.engine = SpotEngine(self.data, broker, strategy, "XRPUSDT", "1h", 250, .02, 20, 30)

    def test_warmup_cash_limit_and_fee_adjusted_protection(self):
        self.engine._poll()
        self.engine._poll()
        features = self.engine.strategy.evaluate.call_args.args[0]
        self.assertEqual(len(features), 206)
        self.assertEqual(features.index[-1], 404)
        self.client.create_order.assert_called_once()
        self.assertLessEqual(Decimal(self.client.create_order.call_args.kwargs["quoteOrderQty"]), 1000)
        self.client.create_oco_order.assert_called_once_with(
            symbol="XRPUSDT", side="SELL", quantity="9.8", aboveType="LIMIT_MAKER",
            abovePrice="104.0", belowType="STOP_LOSS_LIMIT", belowStopPrice="99.0",
            belowPrice="98.80", belowTimeInForce="GTC")
        self.engine._force_exit()
        self.client.v3_delete_order_list.assert_called_once_with(symbol="XRPUSDT", orderListId=123)

    def test_unknown_oco_result_stops_without_duplicate_sell(self):
        self.client.create_oco_order.side_effect = TimeoutError()
        with self.assertRaisesRegex(RuntimeError, "protection unconfirmed"):
            self.engine._poll()
        self.client.create_order.assert_called_once()
        self.assertIsNotNone(self.engine.open_trade)


    def test_definite_rejection_sells_only_net_filled_quantity_and_halts(self):
        self.client.create_oco_order.side_effect = BinanceAPIException(
            None, 400, '{"code":-2010,"msg":"rejected"}'
        )
        self.engine.broker.get_position = Mock(side_effect=[{"amt": 0}, {"amt": 9.8901}, {"amt": .0901}])
        self.client.get_symbol_ticker.return_value = {"price": "100"}
        with self.assertRaisesRegex(RuntimeError, "protective order rejected"):
            self.engine._poll()
        self.assertEqual(self.client.create_order.call_count, 2)
        self.client.create_order.assert_called_with(
            symbol="XRPUSDT", type="MARKET", side="SELL", quantity="9.8", newOrderRespType="FULL"
        )
        self.assertIsNone(self.engine.open_trade)
