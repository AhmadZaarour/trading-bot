"""Custom profile lifecycle, validation and strategy selection."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import main
from backtest.optimize import compare
from config.settings import CONFIG_DIR, SettingsError, SettingsManager
from strategy.profiles import PROFILES, strategy_factory


TREND = {"strategy": "adaptive_futures", "parameters": {"score_min": .72, "allow_range": False}}
QUIET = {"strategy": "adaptive_spot", "parameters": {"vol_mult": 1.4, "require_trend": False}}


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        history = patch("past_data.store.ROOT", Path(temp.name) / "data")
        history.start()
        self.addCleanup(history.stop)
        self.manager = SettingsManager(Path(temp.name))
        copyfile(CONFIG_DIR / "default.yaml", self.manager.defaults_path)

    def test_registry_is_local_and_factories_are_independent(self):
        settings = self.manager.load({
            "custom_profiles": {"trend": TREND, "quiet": QUIET},
            "strategy": {"futures": "trend", "spot": "quiet"},
        })
        config = settings.for_backtest()
        futures = strategy_factory(config, "futures")
        first = futures()
        first.score_min = .1
        self.assertEqual(futures().score_min, .72)
        self.assertFalse(futures().allow_range)
        spot = strategy_factory(config, "spot")()
        self.assertEqual(spot.vol_mult, 1.4)
        self.assertFalse(spot.require_trend)
        self.assertNotIn("trend", PROFILES["futures"])
        self.assertEqual(self.manager.load().custom_profiles, ())
        with self.assertRaisesRegex(SettingsError, "strategy.spot"):
            settings.with_overrides({"strategy": {"spot": "trend"}})

    def test_create_edit_reload_and_delete(self):
        self.manager.save({"custom_profiles": {"trend": TREND, "quiet": QUIET},
                           "strategy": {"futures": "trend"}})
        self.manager.save({"custom_profiles": {"trend": dict(TREND, parameters={"score_min": .65})}})
        saved = self.manager.load()
        self.assertEqual(strategy_factory(saved.to_dict(), "futures")().score_min, .65)
        with self.assertRaises(SettingsError):
            self.manager.save({"custom_profiles": {"trend": None}})
        edited = saved.with_overrides({"strategy": {"futures": "simple"}, "custom_profiles": {"trend": None}})
        self.manager.save(edited.changes_from(saved))
        self.assertEqual(list(dict(self.manager.load().custom_profiles)), ["quiet"])

    def test_reject_invalid_profile_definitions(self):
        for spec in [None, {}, dict(TREND, strategy="os.system"), dict(TREND, path="file"),
                     dict(TREND, parameters={"score_min": 1}), dict(TREND, parameters={"min_rr": 0}),
                     dict(TREND, parameters={"adx_min": 101}), dict(TREND, parameters={"allow_range": 0}),
                     dict(TREND, parameters={"vol_mult": float("nan")}), dict(QUIET, parameters={"score_min": .6})]:
            with self.subTest(spec=spec), self.assertRaises(SettingsError):
                self.manager.load({"custom_profiles": {"invalid": spec}, "strategy": {"futures": "invalid"}})
        for key in ("simple", "volume_12", "bad name", "1x", "x" * 41):
            with self.subTest(key=key), self.assertRaises(SettingsError):
                self.manager.load({"custom_profiles": {key: TREND}})

    def test_simple_copy_keeps_warmup_requirement(self):
        settings = self.manager.load({
            "custom_profiles": {"legacy": {"strategy": "simple", "parameters": {"corrected": True}}},
            "strategy": {"futures": "legacy"}, "LOOKBACK": 200,
        })
        self.assertTrue(strategy_factory(settings.to_dict(), "futures")().corrected)
        with self.assertRaisesRegex(SettingsError, "LOOKBACK"):
            settings.for_testnet("futures")

    def test_menu_creates_and_updates_profile_then_runs_backtest(self):
        inputs = [
            "4", "1", "4", "3",  # Select adaptive_70 and edit it.
            "4", "1.2", "4", "0.72", "5", "n", "6", "trend",
            "3", "2", "30", "7", "0",  # Update ADX on the new profile.
            "5", "7", "y", "0", "2", "1", "1", "0",
        ]
        output = StringIO()
        with redirect_stdout(output), patch("builtins.input", side_effect=inputs), \
                patch("main.Backtester") as tester:
            main.main(manager=self.manager)
        self.assertIn("score_min must be", output.getvalue())
        strategy = tester.call_args.args[2]
        self.assertEqual(strategy.adx_min, 30)
        self.assertFalse(strategy.allow_range)
        self.assertEqual(strategy.score_min, .72)
        saved = self.manager.load()
        self.assertEqual(saved.strategy.futures, "trend")
        self.assertEqual(strategy_factory(saved.to_dict(), "futures")().adx_min, 30)

    def test_custom_candidates_participate_without_changing_baselines(self):
        config = self.manager.load({"custom_profiles": {"trend": TREND, "quiet": QUIET}}).for_backtest()

        def jobs(fn, batch):
            return [{"return": float(name in ("trend", "quiet")), "drawdown": .1, "trades": 50}
                    for _, _, name, _ in batch]

        results, selected = compare(config, jobs)
        self.assertEqual(selected, {"futures": "trend", "spot": "quiet"})
        self.assertIn("holdout", results["futures"]["simple"])
        self.assertIn("double_cost", results["spot"]["quiet"])
        self.assertNotIn("trend", results["spot"])
