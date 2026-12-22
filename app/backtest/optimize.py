"""Chronological parameter comparison. Run from app with python -m backtest.optimize."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from backtest.experiments import metrics, save_experiment
from backtest.offline import HistoricalData, SimulationBroker
from backtest.runner import Backtester
from backtest.spot_simulation import SpotBacktester
from config.settings import SettingsManager
from config.validation import BacktestSettings
from engine.risk import RiskManager
from strategy.profiles import DEFAULTS, parse_profiles, registry, strategy_factory


def periods(config):
    settings = config["BACKTEST"]
    start, end = settings.get("START"), settings.get("END")
    validation = settings.get("VALIDATION_START", BacktestSettings.VALIDATION_START)
    holdout = settings.get("HOLDOUT_START", BacktestSettings.HOLDOUT_START)
    if (start and start >= validation) or validation >= holdout or (end and holdout >= end):
        raise ValueError("Comparison requires START < VALIDATION_START < HOLDOUT_START < END")
    if settings["TAKER_FEE"] * 2 >= 1 or settings["SLIPPAGE_BPS"] * 2 >= 10000:
        raise ValueError("Fees and slippage must remain below 100% when doubled")
    return {"train": (start, validation), "validation": (validation, holdout),
            "holdout": (holdout, end), "double_cost": (holdout, end)}


def candidates(config):
    catalog = registry(parse_profiles(config.get("custom_profiles", {})))
    market = config["BACKTEST"].get("COMPARISON_MARKET", "both")
    return catalog if market == "both" else {market: catalog[market]}


def simulate_period(config, market, strategy, period):
    start, end = periods(config)[period]
    if period == "double_cost":
        settings = config["BACKTEST"].copy()
        for key in ("TAKER_FEE", "SLIPPAGE_BPS"):
            settings[key] *= 2
        config = dict(config, BACKTEST=settings)
    broker = SimulationBroker(config)
    data = HistoricalData(market, config["BACKTEST"].get("DATA_SOURCE", "auto"))
    if market == "spot":
        tester = SpotBacktester(broker, strategy, data, config)
    else:
        tester = Backtester(RiskManager(broker), broker, strategy, data, config)
    trades, curve = tester.simulate(start=start, end=end, verbose=False)
    if len(curve) < 3:
        raise ValueError(f"Too few {market} bars for {period}. Check dates, LOOKBACK and LIMIT.")
    return trades, curve


def evaluate(job):
    config, market, name, period = job
    strategy = strategy_factory(config, market, name)()
    return metrics(*simulate_period(config, market, strategy, period))


def select(results):
    """Prefer the strongest weaker period. Never consult final-period results."""
    def score(name):
        rows = results[name]
        return min(rows[p]["return"] / max(rows[p]["drawdown"], 0.01)
                   for p in ("train", "validation"))

    eligible = [name for name, rows in results.items()
                if rows["train"]["trades"] >= 30 and rows["validation"]["trades"] >= 10]
    return max(eligible, key=score) if eligible else None


def compare(config, run_jobs):
    periods(config)
    catalog = candidates(config)
    results = {m: {name: {} for name in profiles} for m, profiles in catalog.items()}

    def run(jobs):
        for (_, market, name, period), metrics in zip(jobs, run_jobs(evaluate, jobs), strict=True):
            results[market][name][period] = metrics

    run([(config, market, name, period) for market, profiles in catalog.items()
         for name in profiles for period in ("train", "validation")])
    # Freeze both selections before evaluating any holdout bars.
    selected = {market: select(rows) for market, rows in results.items()}
    run([(config, market, name, period) for market, profiles in catalog.items()
         for name in profiles if name in (DEFAULTS[market], selected[market])
         for period in ("holdout", "double_cost")])
    return results, selected


def report(results, selected, config):
    windows = periods(config)
    start, validation = windows["train"]
    holdout, end = windows["holdout"]
    initial_balance = config["BACKTEST"]["INITIAL_BALANCE"]
    interval = "hourly" if config["INTERVAL"] == "1h" else config["INTERVAL"]
    lines = [f"# {config['SYMBOL']} {interval} strategy comparison", "",
             f"Training ends before {validation}. Validation ends before {holdout}. "
             f"The holdout begins on that date. Each period starts flat with {initial_balance:,} USDT.",
             "", "Cells show net return / maximum drawdown / closed trades. "
             "The last column repeats the holdout at twice the fees and slippage.",
             "", "The selection maximizes the lower of the training and validation "
             "return-to-drawdown ratios, with a 1% drawdown floor. A profile needs at "
             "least 30 training and 10 validation trades. Ranking does not imply profitability."]
    if start or end:
        lines.extend(["", f"UTC window begins {start or 'at the first available bar'} "
                      f"and ends {('before ' + end) if end else 'at the last available bar'}."])
    for market, rows in results.items():
        lines.extend(["", f"## {market.title()}", "",
                      f"Baseline `{DEFAULTS[market]}` · Selected `{selected[market] or 'none'}`", "",
                      "| Profile | Training | Validation | Holdout | Double costs |",
                      "|---|---:|---:|---:|---:|"])
        for name, profile_results in rows.items():
            cells = [f"`{name}`"]
            for period in windows:
                m = profile_results.get(period)
                cells.append(f"{m['return']:+.2%} / {m['drawdown']:.2%} / {m['trades']}" if m else "—")
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "The holdout was excluded from profile selection. "])
    if config["BACKTEST"].get("DATA_SOURCE") == "bundled":
        lines[-1] += "Aggregate results for the full history were previously viewed, so this is a retrospective comparison. "
        if "spot" in results:
            lines[-1] += "The spot file has one missing hour. "
    lines[-1] += "See the README for model assumptions and limitations."
    return "\n".join(lines) + "\n"


def run_comparison(config, workers=2):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results, selected = compare(config, pool.map)
    text = report(results, selected, config)
    if config.get("custom_profiles"):
        text += "\n## Custom profiles\n\n"
        for name, profile in parse_profiles(config["custom_profiles"]):
            if profile.market not in results:
                continue
            params = ", ".join(f"{k}={v}" for k, v in profile.parameters)
            text += f"- `{name}` uses `{profile.strategy}` with `{params}`.\n"
    if config["BACKTEST"].get("SAVE_RESULTS"):
        save_experiment(config, "comparison", list(results), {"selected": selected, "profiles": results}, text)
    return text


def study_cli(run, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overrides", type=Path, help="YAML settings for this run only")
    parser.add_argument("--save-results", action="store_true", help="Archive settings, metrics and report")
    args = parser.parse_args()
    try:
        config = SettingsManager().load(args.overrides).for_backtest()
        if args.save_results:
            config["BACKTEST"]["SAVE_RESULTS"] = True
        text = run(config, args.workers)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)


def main():
    study_cli(run_comparison, __doc__)


if __name__ == "__main__":
    main()
