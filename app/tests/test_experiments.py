"""Configurable simulation windows and local experiment records."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import yaml

import main
from backtest import experiments, optimize
from config.settings import SettingsError, SettingsManager, read_yaml


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "experiments"
        storage = patch.object(experiments, "ROOT", self.root)
        storage.start()
        self.addCleanup(storage.stop)
        self.settings = SettingsManager().defaults().with_overrides({"BACKTEST": {"DATA_SOURCE": "bundled"}})
        self.window = {"START": "2025-08-01", "END": "2025-08-15", "SAVE_RESULTS": True}

    def test_dates_and_comparison_constraints(self):
        for changes in ({"START": "2025-02-29"}, {"END": 1}, {"SAVE_RESULTS": 1},
                        {"VALIDATION_START": "2025-08-01"}, {"COMPARISON_MARKET": "all"},
                        {"START": "2025-01-01", "END": "2025-01-01"}):
            with self.subTest(changes=changes), self.assertRaises(SettingsError):
                self.settings.with_overrides({"BACKTEST": changes})
        config = self.settings.with_overrides({"BACKTEST": self.window}).for_backtest()
        with self.assertRaisesRegex(ValueError, "VALIDATION_START"):
            optimize.periods(config)
        with self.assertRaisesRegex(ValueError, "doubled"):
            optimize.periods(self.settings.with_overrides({"BACKTEST": {"TAKER_FEE": .5}}).for_backtest())

    def test_invalid_unquoted_yaml_date_is_a_settings_error(self):
        path = self.root.parent / "dates.yaml"
        path.write_text("BACKTEST: {START: 2025-02-29}\n")
        with self.assertRaisesRegex(SettingsError, "dates.yaml"):
            read_yaml(path)

    def test_date_input_and_filtered_comparison_archive(self):
        settings = self.settings.with_overrides(yaml.safe_load("""
BACKTEST:
  START: 2024-01-01
  END: 2025-09-01
  VALIDATION_START: 2024-10-01
  HOLDOUT_START: 2025-05-01
  COMPARISON_MARKET: spot
  SAVE_RESULTS: true
"""))
        config = settings.for_backtest()
        self.assertEqual(optimize.periods(config)["validation"], ("2024-10-01", "2025-05-01"))
        self.assertEqual(list(optimize.candidates(config)), ["spot"])
        metrics = {"return": .02, "drawdown": .01, "trades": 31}
        with patch.object(optimize, "evaluate", return_value=metrics), \
                patch.object(optimize, "ProcessPoolExecutor") as pool:
            pool.return_value.__enter__.return_value.map = map
            report = optimize.run_comparison(config)
        self.assertIn("2024-10-01", report)
        self.assertNotIn("## Futures", report)
        path = experiments.saved_reports()[0]
        self.assertEqual(path.read_text(), report)
        results = json.loads((path.parent / "results.json").read_text())
        self.assertEqual(list(results["results"]["selected"]), ["spot"])
        self.assertEqual(list(results["data_sha256"]), ["spot"])

    def test_single_run_archives_exact_window_metrics_and_trade_log(self):
        config = self.settings.with_overrides({"BACKTEST": self.window}).for_backtest()
        with redirect_stdout(StringIO()):
            main.run_backtest("futures", config)
        directory = experiments.saved_reports()[0].parent
        self.assertEqual(yaml.safe_load((directory / "settings.yaml").read_text()), config)
        record = json.loads((directory / "results.json").read_text())
        equity = pd.read_csv(directory / "equity.csv")
        trades = pd.read_csv(directory / "trades.csv")
        analytics = record["results"]["analytics"]
        grouped = pd.read_csv(directory / "analytics.csv")
        self.assertIn("## Trade analytics", (directory / "report.md").read_text())
        self.assertTrue({"regime", "mae_r", "mfe_r", "entry_hour_utc", "entry_weekday_utc"} <= set(trades))
        self.assertGreater(len(trades), 0)
        self.assertAlmostEqual(analytics["overall"]["expectancy"], trades.pnl.mean())
        self.assertAlmostEqual(grouped.loc[grouped.group == "exit_reason", "net_pnl"].sum(), trades.pnl.sum())
        self.assertEqual(len(equity), 14 * 24 + 1)
        self.assertEqual(equity.candle_open_utc.iloc[1], "2025-08-01 00:00:00")
        self.assertEqual(equity.candle_open_utc.iloc[-1], "2025-08-14 23:00:00")
        self.assertEqual(len(trades), record["results"]["trades"])
        self.assertAlmostEqual(equity.equity.iloc[-1], record["results"]["final_balance"])
        self.assertAlmostEqual(equity.equity.iloc[-1] - equity.equity.iloc[0], trades.pnl.sum())

    def test_empty_period_and_failed_save_leave_no_partial_reports(self):
        config = self.settings.with_overrides({"BACKTEST": dict(self.window, END="2023-01-25",
                                                               START="2023-01-01")}).for_backtest()
        with self.assertRaisesRegex(ValueError, "warmup"):
            main.run_backtest("spot", config)
        with self.assertRaises(ValueError):
            experiments.save_experiment(config, "spot", ["spot"], {"bad": float("nan")}, "report")
        self.assertEqual(experiments.saved_reports(), [])

    def test_menu_toggle_save_no_trade_history_and_no_overwrite(self):
        answers = ["5", "5", "9", "2025-08-01", "10", "2025-08-02", "14", "yes", "0", "0",
                   "2", "2", "1", "2", "2", "1", "8", "1", "0", "y"]
        log = StringIO()
        with redirect_stdout(log), patch("builtins.input", side_effect=answers), \
                patch("strategy.adaptive_strategy.AdaptiveSpotStrategy.test_evaluate", return_value=None):
            main.main(self.settings)
        self.assertEqual(len(experiments.saved_reports()), 2)
        self.assertIn("# Spot backtest", log.getvalue())
        folder = experiments.saved_reports()[0].parent
        self.assertTrue(pd.read_csv(folder / "trades.csv").empty)
        self.assertEqual(pd.read_csv(folder / "analytics.csv").trades.tolist(), [0])
