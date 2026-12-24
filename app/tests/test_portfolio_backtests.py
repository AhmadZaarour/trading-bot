"""Shared-capital simulations driven by scripted signals and isolated history."""

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pandas as pd
import yaml

import main
from backtest import experiments
from backtest.portfolio import PortfolioBacktester
from config.settings import CONFIG_DIR, SettingsError, SettingsManager
from past_data.store import Dataset


PAIRS = ["BTCUSDT", "ETHUSDT"]
LONG = dict(signal="long", entry=100, sl=90, tp=110)
SHORT = dict(signal="short", entry=100, sl=110, tp=90)


def history(bars=6, start="2025-01-01"):
    index = pd.date_range(start, periods=bars, freq="h", name="open_time")
    return pd.DataFrame(dict(open=100., high=101., low=99., close=100., volume=1.,
                             close_time=(index + pd.Timedelta(hours=1)).as_unit("ms").asi8 - 1), index=index)


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manager = SettingsManager(self.root)
        copyfile(CONFIG_DIR / "default.yaml", self.manager.defaults_path)
        for target, name in (("past_data.store.ROOT", "data"), ("backtest.experiments.ROOT", "experiments")):
            storage = patch(target, self.root / name)
            storage.start()
            self.addCleanup(storage.stop)
        self.settings = self.manager.load({"SYMBOL": PAIRS, "LOOKBACK": 1,
                                           "BACKTEST": {"TAKER_FEE": 0, "SLIPPAGE_BPS": 0}})
        self.frames = {symbol: history() for symbol in PAIRS}

    def make_tester(self, signals, market="futures", **changes):
        settings = self.settings.with_overrides(changes)
        with patch.object(Dataset, "source", return_value=Path("test.parquet")):
            config = settings.for_portfolio(market)
        tester = PortfolioBacktester(market, config)
        tester.data.latest_df = lambda symbol, **kwargs: self.frames[symbol]
        indicators = patch("backtest.portfolio.add_indicators", side_effect=lambda df: df)
        indicators.start()
        self.addCleanup(indicators.stop)

        def strategy(symbol):
            def signal(frame, i):
                self.assertEqual(len(frame), i + 1)
                return signals.get(symbol, {}).get(i)
            return Mock(test_evaluate=signal)

        tester.factories = {s: (lambda symbol=s: strategy(symbol)) for s in tester.symbols}
        return tester

    def test_priority_and_no_same_bar_reuse(self):
        # BTC hits the target on its entry bar. ETH must wait for a new signal.
        self.frames["BTCUSDT"].iloc[2, 1] = 115
        signals = {"BTCUSDT": {1: LONG}, "ETHUSDT": {1: LONG, 2: LONG}}
        tester = self.make_tester(signals, RISK={"MAX_POSITIONS": 1})
        trades, curve = tester.simulate()
        self.assertEqual([(t["symbol"], t["entry_i"]) for t in trades], [("BTCUSDT", 2), ("ETHUSDT", 3)])
        self.assertEqual(tester.unfilled["ETHUSDT"], 1)
        self.assertGreater(trades[1]["qty"], trades[0]["qty"])
        self.assertEqual(tester.peak_positions, 1)
        self.assertEqual(tester.portfolio.reservations, {})
        self.assertEqual(tester.simulate(), (trades, curve))
        reverse = self.make_tester(signals, SYMBOL=PAIRS[::-1], RISK={"MAX_POSITIONS": 1})
        self.assertEqual([t["symbol"] for t in reverse.simulate()[0]], ["ETHUSDT"])

    def test_futures_opposing_trades_mark_one_equity_curve_and_reconcile_costs(self):
        self.frames["BTCUSDT"].iloc[2, 1:4] = [106, 99, 105]
        self.frames["ETHUSDT"].iloc[2, 1:4] = [101, 96, 97]
        tester = self.make_tester({"BTCUSDT": {1: LONG}, "ETHUSDT": {1: SHORT}},
                                  BACKTEST={"TAKER_FEE": .001, "SLIPPAGE_BPS": 5})
        trades, curve = tester.simulate()
        self.assertEqual(len(curve), 6)
        self.assertEqual(tester.peak_positions, 2)
        btc, eth = trades
        self.assertAlmostEqual(curve[2], 1000 - btc["entry_fee"] - eth["entry_fee"]
                               + (105 - btc["entry"]) * btc["qty"] + (eth["entry"] - 97) * eth["qty"])
        self.assertAlmostEqual(curve[-1], 1000 + sum(t["pnl"] for t in trades))
        for t in trades:
            self.assertAlmostEqual(t["quote_pnl"] - t["fees"] - t["slippage_cost"], t["pnl"])
        self.assertAlmostEqual(btc["mfe"], (106 - btc["entry"]) * btc["qty"])
        self.assertAlmostEqual(eth["mfe"], (eth["entry"] - 96) * eth["qty"])
        self.assertTrue(all(t["exit_reason"] == "end_of_data" for t in trades))

    def test_risk_margin_and_worker_limits(self):
        signals = {s: {1: LONG} for s in PAIRS}
        tester = self.make_tester(signals, RISK={"MAX_PORTFOLIO_RISK": .03})
        first, second = tester.simulate()[0]
        self.assertLess(second["qty"], first["qty"])
        self.assertLessEqual((first["qty"] + second["qty"]) * 11, 30)
        tester = self.make_tester(signals, RISK={"MAX_MARGIN_FRACTION": .05})
        self.assertLessEqual(sum(t["qty"] * 100 / 5 for t in tester.simulate()[0]), 50)
        tester = self.make_tester(signals, futures_workers={"ETHUSDT": {"profile": "adaptive_70",
                                                                        "risk_per_trade": .005}})
        self.assertEqual(tester.profiles["ETHUSDT"], "adaptive_70")
        self.assertLessEqual(tester.simulate()[0][1]["qty"] * 11, 5)

    def test_open_losses_reduce_size_but_paper_gains_do_not_increase_it(self):
        sizes = []
        for opening in (95, 100, 105):
            self.frames["BTCUSDT"].iloc[3, :4] = [opening, 106, 94, 100]
            tester = self.make_tester({"BTCUSDT": {1: LONG}, "ETHUSDT": {2: LONG}})
            trades, _ = tester.simulate()
            sizes.append(trades[1]["qty"])
        self.assertLess(sizes[0], sizes[1])
        self.assertEqual(sizes[1], sizes[2])

    def test_spot_reserves_cash_and_ignores_shorts(self):
        for frame in self.frames.values():
            frame["low"] = 100.  # Keep the first purchase open through the second fill.
        tight = dict(LONG, sl=99.9)
        tester = self.make_tester({"BTCUSDT": {1: tight}, "ETHUSDT": {1: SHORT, 2: tight}}, "spot",
                                  BACKTEST={"TAKER_FEE": .001})
        trades, _ = tester.simulate()
        self.assertEqual(tester.peak_positions, 2)
        self.assertLessEqual(sum(t["entry"] * t["qty"] + t["entry_fee"] for t in trades), 1000)
        self.assertEqual([t["entry_i"] for t in trades], [2, 3])
        self.assertEqual(tester.unfilled["ETHUSDT"], 0)

    def test_per_pair_filters_and_yaml_merge(self):
        self.manager.save({"portfolio_filters": {"futures": {"BTCUSDT": {"MIN_NOTIONAL": 500}}}})
        self.assertEqual(yaml.safe_load(self.manager.user_path.read_text())["portfolio_filters"],
                         {"futures": {"BTCUSDT": {"MIN_NOTIONAL": 500}}})
        self.settings = self.manager.load({"SYMBOL": PAIRS, "LOOKBACK": 1})
        tester = self.make_tester({s: {1: LONG} for s in PAIRS},
                                  portfolio_filters={"futures": {"ETHUSDT": {"STEP_SIZE": .5}}})
        trades, _ = tester.simulate()
        self.assertEqual([(t["symbol"], t["qty"]) for t in trades], [("ETHUSDT", 1.5)])
        self.assertEqual(tester.unfilled["BTCUSDT"], 1)
        for filters in ({"wrong": {}}, {"spot": {"ETHUSDT": {"TICK_SIZE": 0}}},
                        {"spot": {"AAAUSDT": {"MIN_QTY": 1}}}):
            with self.assertRaises(SettingsError):
                self.settings.with_overrides({"portfolio_filters": filters})

    def test_common_window_alignment_and_missing_bar_rejection(self):
        self.frames["ETHUSDT"] = history(start="2025-01-01 01:00")
        tester = self.make_tester({})
        tester.simulate(start="2025-01-01 03:00", end="2025-01-01 05:00")
        self.assertEqual(list(tester.bar_times), list(self.frames["BTCUSDT"].index[3:5]))
        self.frames["ETHUSDT"] = self.frames["ETHUSDT"].drop(self.frames["ETHUSDT"].index[2])
        with self.assertRaisesRegex(ValueError, "ETHUSDT has gaps"):
            tester.simulate()
        self.frames["ETHUSDT"] = history(start="2025-01-02")
        with self.assertRaisesRegex(ValueError, "overlapping"):
            tester.simulate()

    def test_preflight_checks_all_pairs_and_rejects_mixed_intervals(self):
        Dataset("futures", "BTCUSDT", "1h").write(history())
        with self.assertRaisesRegex(SettingsError, "ETHUSDT"):
            self.settings.for_portfolio("futures")
        changed = self.settings.with_overrides({"futures_workers": {"BTCUSDT": {"interval": "4h"}}})
        with self.assertRaisesRegex(SettingsError, "global interval"):
            changed.for_portfolio("futures")
        with self.assertRaisesRegex(SettingsError, "two pairs"):
            self.manager.defaults().for_portfolio("spot")
        Dataset("futures", "AAAUSDT", "1h").write(history())
        with self.assertRaisesRegex(SettingsError, "portfolio_filters"):
            self.settings.with_overrides({"SYMBOL": ["BTCUSDT", "AAAUSDT"]}).for_portfolio("futures")

    def test_menu_and_saved_experiment_are_offline(self):
        for symbol in PAIRS:
            Dataset("spot", symbol, "1h").write(history(480))
        settings = self.settings.with_overrides({"BACKTEST": {"SAVE_RESULTS": True}})
        output = StringIO()
        with patch("builtins.input", side_effect=["11", "2", "1", "0"]), patch("main.run_testnet") as trade, \
                patch("requests.Session.request", side_effect=AssertionError), redirect_stdout(output):
            main.main(settings, self.manager)
        trade.assert_not_called()
        self.assertIn("Spot portfolio", output.getvalue())
        folder = experiments.saved_reports()[0].parent
        saved = json.loads((folder / "results.json").read_text())
        self.assertEqual(saved["data_sha256"]["spot"], {
            s: hashlib.sha256(Dataset("spot", s, "1h").path.read_bytes()).hexdigest() for s in PAIRS})
        self.assertEqual(list(saved["results"]["symbols"]), PAIRS)
        self.assertIn("Trade analytics", output.getvalue())
        self.assertEqual(saved["results"]["analytics"]["overall"]["trades"], 0)
        self.assertTrue((folder / "analytics.csv").is_file())
        self.assertEqual(yaml.safe_load((folder / "settings.yaml").read_text()), settings.for_portfolio("spot"))
        self.assertIn("symbol", pd.read_csv(folder / "trades.csv").columns)
        self.assertAlmostEqual(pd.read_csv(folder / "equity.csv").equity.iloc[-1], 1000)
