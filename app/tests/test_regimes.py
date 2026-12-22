"""Causal classification, frozen choices and offline-only selection tests."""

from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import Mock, patch

import pandas as pd

import main
from backtest import regimes
from config.settings import SettingsManager


def candles():
    return pd.DataFrame([{"close": 100., "atr": 1., "adx": 25., "ema_20": 102., "ema_50": 100.}]
                        * (regimes.WINDOW + 2))


def sample(mean, count=40):
    return {"trades": count, "return": mean, "drawdown": .1,
            "regimes": {r: {"mean": mean, "count": count} for r in regimes.REGIMES}}


class RegimeTests(unittest.TestCase):
    def setUp(self):
        self.settings = SettingsManager().defaults().with_overrides({"BACKTEST": {"DATA_SOURCE": "bundled"}})

    def test_only_prior_volatility_and_signal_bar_are_used(self):
        data = candles()
        i = regimes.WINDOW
        self.assertIsNone(regimes.classify(data, i - 1))
        self.assertEqual(regimes.classify(data, i), "uptrend")
        data.loc[i + 1, ["adx", "atr", "ema_20"]] = [0, 10000, 0]
        self.assertEqual(regimes.classify(data, i), "uptrend")
        data.loc[i, "ema_20"] = 99
        self.assertEqual(regimes.classify(data, i), "downtrend")
        data.loc[i, "adx"] = 24.99
        self.assertEqual(regimes.classify(data, i), "range")
        data.loc[i, "atr"] = 1.5
        self.assertEqual(regimes.classify(data, i), "volatile")
        data.loc[i, "close"] = 200
        self.assertEqual(regimes.classify(data, i), "range")

    def test_route_requires_two_positive_samples_and_ignores_holdout(self):
        rows = {
            "thin_train": {"train": sample(.8, 9), "validation": sample(.8)},
            "thin_validation": {"train": sample(.8), "validation": sample(.8, 4)},
            "zero": {"train": sample(0), "validation": sample(.9)},
            "loss": {"train": sample(.4), "validation": sample(-.1)},
        }
        self.assertEqual(regimes.choose_routes(rows), dict.fromkeys(regimes.REGIMES))
        rows["unstable"] = {"train": sample(.01), "validation": sample(.5), "holdout": sample(.9)}
        rows["balanced"] = {"train": sample(.03, 10), "validation": sample(.02, 5), "holdout": sample(-.9)}
        rows["balanced"]["validation"]["regimes"]["range"]["count"] = 0
        choices = regimes.choose_routes(rows)
        self.assertEqual(choices["range"], "unstable")
        self.assertEqual(choices["uptrend"], "balanced")

    def test_skips_unassigned_regimes_and_locks_in_signal_label(self):
        data = candles()
        strategy = Mock()
        strategy.test_evaluate.return_value = {"signal": "long"}
        routes = {"uptrend": "a"}
        selector = regimes.RegimeSelector(routes, {"a": strategy})
        routes.clear()
        i = regimes.WINDOW
        self.assertEqual(selector.test_evaluate(data.iloc[:i+1], i), {"signal": "long"})
        data.loc[i + 1, "atr"] = 10
        self.assertIsNone(selector.test_evaluate(data, i + 1))
        strategy.test_evaluate.assert_called_once()
        self.assertEqual(selector.by_entry, {i + 1: "uptrend"})

    def test_calibration_uses_net_pnl_and_pretrade_balance(self):
        def simulate(config, market, strategy, period):
            strategy.by_entry = {20: "uptrend", 35: "range"}
            return [{"entry_i": 20, "pnl": 100}, {"entry_i": 35, "pnl": -55}], [1000, 1100, 1045]

        with patch.object(regimes, "simulate_period", side_effect=simulate):
            stats = regimes.calibration((self.settings.for_backtest(), "futures", "simple", "train"))
        self.assertAlmostEqual(stats["regimes"]["uptrend"]["mean"], .1)
        self.assertAlmostEqual(stats["regimes"]["range"]["mean"], -.05)
        self.assertIsNone(stats["regimes"]["volatile"]["mean"])

    def test_holdout_and_double_cost_receive_same_frozen_policies(self):
        config = self.settings.with_overrides({"BACKTEST": {"COMPARISON_MARKET": "spot"}}).for_backtest()
        batches = []

        def execute(fn, jobs):
            batches.append(jobs)
            if fn == regimes.calibration:
                return [sample(.2 if name == "volume_10" else .01) for _, _, name, _ in jobs]
            return [sample(-.9) for _ in jobs]

        results = regimes.study(config, execute)
        self.assertEqual(list(results), ["spot"])
        self.assertEqual({job[3] for job in batches[0]}, {"train", "validation"})
        self.assertEqual({job[3] for job in batches[1]}, {"holdout", "double_cost"})
        for standard, stressed in zip(batches[1][::2], batches[1][1::2]):
            self.assertEqual(standard[:3], stressed[:3])
        self.assertEqual(results["spot"]["policies"]["selected"], "volume_10")
        self.assertEqual(results["spot"]["policies"]["regime"]["volatile"], "volume_10")
        self.assertEqual(config["strategy"]["spot"], "volume_12")

    def test_research_menu_does_not_trade_or_save_settings(self):
        with patch("builtins.input", side_effect=["9", "n", "9", "y", "0"]), \
                patch("cli.menu.run_research", return_value="research") as run, \
                patch("main.run_testnet") as trade, patch("main.SettingsManager.save") as save, \
                redirect_stdout(StringIO()):
            main.main(self.settings)
        run.assert_called_once_with(self.settings.for_backtest())
        trade.assert_not_called()
        save.assert_not_called()
