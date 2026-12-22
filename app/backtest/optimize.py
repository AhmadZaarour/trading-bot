"""Chronological parameter comparison. Run from app with python -m backtest.optimize."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from backtest.offline import HistoricalData, SimulationBroker
from backtest.runner import Backtester
from backtest.spot_simulation import SpotBacktester
from config.settings import SettingsError, SettingsManager
from engine.risk import RiskManager
from strategy.profiles import DEFAULTS, parse_profiles, registry, strategy_factory


VALIDATION = "2024-11-01"
HOLDOUT = "2025-07-01"
PERIODS = {
    "train": (None, VALIDATION),
    "validation": (VALIDATION, HOLDOUT),
    "holdout": (HOLDOUT, None),
    "double_cost": (HOLDOUT, None),
}


def evaluate(job):
    config, market, name, period = job
    start, end = PERIODS[period]
    if period == "double_cost":
        settings = config["BACKTEST"].copy()
        for key in ("TAKER_FEE", "SLIPPAGE_BPS"):
            settings[key] *= 2
        config = dict(config, BACKTEST=settings)
    broker = SimulationBroker(config)
    strategy = strategy_factory(config, market, name)()
    data = HistoricalData(market)
    if market == "spot":
        tester = SpotBacktester(broker, strategy, data, config)
    else:
        tester = Backtester(RiskManager(broker), broker, strategy, data, config)
    trades, curve = tester.simulate(start=start, end=end, verbose=False)
    if len(curve) < 2:
        raise ValueError(f"No {market} bars for {period}")
    equity = np.asarray(curve)
    drawdown = 1 - equity / np.maximum.accumulate(equity)
    return {
        "trades": len(trades),
        "return": float(equity[-1] / equity[0] - 1),
        "drawdown": float(drawdown.max()),
    }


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
    catalog = registry(parse_profiles(config.get("custom_profiles", {})))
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


def report(results, selected, initial_balance):
    lines = ["# XRPUSDT hourly strategy comparison", "",
             f"Training ends before {VALIDATION}. Validation ends before {HOLDOUT}. "
             f"The holdout begins on that date. Each period starts flat with {initial_balance:,} USDT.",
             "", "Cells show net return / maximum drawdown / closed trades. "
             "The last column repeats the holdout at twice the fees and slippage.",
             "", "The selection maximizes the lower of the training and validation "
             "return-to-drawdown ratios, with a 1% drawdown floor. A profile needs at "
             "least 30 training and 10 validation trades. Ranking does not imply profitability."]
    for market, rows in results.items():
        lines.extend(["", f"## {market.title()}", "",
                      f"Baseline `{DEFAULTS[market]}` · Selected `{selected[market] or 'none'}`", "",
                      "| Profile | Training | Validation | Holdout | Double costs |",
                      "|---|---:|---:|---:|---:|"])
        for name, periods in rows.items():
            cells = [f"`{name}`"]
            for period in PERIODS:
                m = periods.get(period)
                cells.append(f"{m['return']:+.2%} / {m['drawdown']:.2%} / {m['trades']}" if m else "—")
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "The holdout was excluded from profile selection. Aggregate results "
                  "for the full history were previously viewed, so this is a retrospective "
                  "comparison. The spot file has one missing hour. See the README for model "
                  "assumptions and limitations."])
    return "\n".join(lines) + "\n"


def run_comparison(config, workers=2):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        text = report(*compare(config, pool.map), config["BACKTEST"]["INITIAL_BALANCE"])
    if config.get("custom_profiles"):
        text += "\n## Custom profiles\n\n"
        for name, profile in parse_profiles(config["custom_profiles"]):
            params = ", ".join(f"{k}={v}" for k, v in profile.parameters)
            text += f"- `{name}` uses `{profile.strategy}` with `{params}`.\n"
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overrides", type=Path, help="YAML settings for this run only")
    args = parser.parse_args()
    try:
        config = SettingsManager().load(args.overrides).for_backtest()
    except SettingsError as exc:
        parser.error(str(exc))
    text = run_comparison(config, args.workers)
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
