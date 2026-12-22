"""Deterministic execution scenarios independent of the trading strategies."""
import unittest
from unittest.mock import Mock, patch

import pandas as pd

import main
from backtest.offline import HistoricalData, SimulationBroker
from backtest.runner import Backtester
from backtest.spot_simulation import SpotBacktester
from config.settings import SettingsManager
from engine.risk import RiskManager


LONG = {"signal": "long", "entry": 100, "sl": 90, "tp": 110}
SHORT = {"signal": "short", "entry": 100, "sl": 110, "tp": 90}
FLAT = (100, 101, 99, 100)


class BacktestTests(unittest.TestCase):
    def setUp(self):
        # Synthetic bars already have all fields used by the scripted strategy.
        indicators = patch("backtest.runner.add_indicators", side_effect=lambda frame: frame)
        indicators.start()
        self.addCleanup(indicators.stop)
        self.config = {
            "SYMBOL": "XRPUSDT", "INTERVAL": "1h", "LOOKBACK": 0,
            "RISK": {"RISK_PER_TRADE": 0.02, "MAX_LEVERAGE": 5, "MAX_BARS_PER_TRADE": 20},
            "BACKTEST": {"TAKER_FEE": 0, "SLIPPAGE_BPS": 0},
        }

    def make_tester(self, rows, signals=None, spot=False):
        data = Mock()
        data.latest_df.return_value = pd.DataFrame(
            rows, columns=["open", "high", "low", "close"],
            index=pd.date_range("2025-01-01", periods=len(rows), freq="h"),
        )
        strategy = Mock()
        if signals is None:
            signals = {0: LONG}

        def signal(frame, i):
            self.assertEqual(len(frame), i + 1, "strategy can see future bars")
            return signals.get(i)

        strategy.test_evaluate.side_effect = signal
        broker = SimulationBroker(self.config)
        if spot:
            return SpotBacktester(broker, strategy, data, self.config)
        return Backtester(RiskManager(broker), broker, strategy, data, self.config)

    def test_twenty_distinct_bars_and_repeatable_simulation(self):
        rows = [FLAT] * 20 + [(100, 105, 98, 104), FLAT]
        tester = self.make_tester(rows)
        trades, curve = tester.simulate()
        self.assertEqual(len(curve), len(rows) + 1)
        self.assertEqual(len(trades), 1)
        trade = trades[0]
        self.assertEqual(trade["bars_open"], 20)
        self.assertEqual(trade["exit_time"] - trade["entry_time"], pd.Timedelta(hours=19))
        self.assertEqual(trade["exit_reason"], "timeout")
        self.assertEqual(trade["exit_price"], 104)
        self.assertEqual(tester.simulate(), (trades, curve))

    def test_entry_bar_touches_both_exits_before_timeout(self):
        self.config["RISK"]["MAX_BARS_PER_TRADE"] = 1
        for signal in (LONG, SHORT):
            with self.subTest(side=signal["signal"]):
                trades, _ = self.make_tester([FLAT, (101, 115, 85, 100)], {0: signal}).simulate()
                self.assertEqual(trades[0]["entry"], 101)
                self.assertEqual(trades[0]["exit_price"], signal["sl"])
                self.assertEqual(trades[0]["exit_reason"], "stop")
                self.assertEqual(trades[0]["bars_open"], 1)

    def test_gap_exit_at_open_before_intrabar_extremes(self):
        for signal, reason in [(LONG, "stop"), (SHORT, "target")]:
            with self.subTest(side=signal["signal"]):
                rows = [FLAT, FLAT, (85, 120, 81, 110)]
                trades, _ = self.make_tester(rows, {0: signal}).simulate()
                self.assertEqual(trades[0]["exit_reason"], reason)
                self.assertEqual(trades[0]["exit_price"], 85)

    def test_invalid_gap_entry_skipped_without_losing_next_signal(self):
        rows = [FLAT, (80, 101, 80, 100), FLAT]
        trades, curve = self.make_tester(rows, {0: LONG, 1: SHORT}).simulate()
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["side"], "short")
        self.assertEqual(trades[0]["entry_i"], 2)
        self.assertEqual(len(curve), 4)

    def test_short_costs_equity_and_forced_exit(self):
        self.config["BACKTEST"].update(TAKER_FEE=0.001, SLIPPAGE_BPS=10)
        tester = self.make_tester([FLAT, (100, 100, 94, 95), (95, 96, 91, 92)], {0: SHORT})
        trades, curve = tester.simulate()
        trade = trades[0]
        qty = trade["qty"]
        self.assertEqual(trade["exit_reason"], "end_of_data")
        self.assertAlmostEqual(trade["entry"], 99.9)
        self.assertAlmostEqual(trade["exit_price"], 92.092)
        self.assertAlmostEqual(curve[2], 1000 + (99.9 - 95 - 0.0999) * qty)
        pnl = (99.9 - 92.092 - 0.0999 - 0.092092) * qty
        self.assertAlmostEqual(trade["pnl"], pnl)
        self.assertAlmostEqual(curve[-1], 1000 + pnl)

    def test_spot_cap_covers_fees_and_marks_equity_each_bar(self):
        self.config["BACKTEST"].update(TAKER_FEE=0.001, SLIPPAGE_BPS=10)
        rows = [FLAT, (100, 102, 100, 101), (101, 104, 100, 103)]
        tester = self.make_tester(rows, {0: dict(LONG, sl=99.9)}, spot=True)
        trades, curve = tester.simulate()
        self.assertEqual(len(curve), 4)
        trade = trades[0]
        self.assertEqual(trade["qty"], 9.9)
        self.assertEqual(trade["exit_reason"], "end_of_data")
        self.assertAlmostEqual(curve[2], 1000 + (101 - 100.1 - 0.1001) * 9.9)
        self.assertAlmostEqual(curve[-1], 1000 + trade["pnl"])

    def test_spot_rejects_shorts_and_unfillable_last_signal(self):
        trades, curve = self.make_tester([FLAT, FLAT], {0: SHORT, 1: LONG}, spot=True).simulate()
        self.assertEqual(trades, [])
        self.assertEqual(curve, [1000, 1000, 1000])

    def test_minimum_notional(self):
        self.config["BACKTEST"]["MIN_NOTIONAL"] = 500
        for spot in (False, True):
            self.assertEqual(self.make_tester([FLAT, FLAT], spot=spot).simulate()[0], [])

    def test_offline_modes_do_not_construct_exchange_clients(self):
        choices = ["2", "1", "1", "2", "2", "1", "0"]  # Futures backtest, spot backtest, exit.
        with patch("engine.broker.Client") as futures, patch("engine.spot_broker.Client") as spot, \
                patch("engine.data.Client") as data, patch("builtins.input", side_effect=choices), \
                patch.object(Backtester, "run", autospec=True) as run:
            settings = SettingsManager().defaults()
            main.main(settings)
        self.assertEqual([call.args[0].market for call in run.call_args_list], ["Futures", "Spot"])
        futures.assert_not_called()
        spot.assert_not_called()
        data.assert_not_called()

    def test_bundled_data_rejects_mislabeled_inputs(self):
        for symbol, interval in [("BTCUSDT", "1h"), ("XRPUSDT", "1d")]:
            with self.assertRaisesRegex(ValueError, "hourly XRPUSDT"):
                HistoricalData("futures", "bundled").latest_df(symbol, interval)
