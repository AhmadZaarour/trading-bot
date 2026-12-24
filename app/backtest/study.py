"""Compare independent entry families and exits offline. Run from app with python -m backtest.study."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

import pandas as pd

from backtest.analytics import summarize
from backtest.exits import POLICIES
from backtest.experiments import metrics, save_experiment
from backtest.offline import HistoricalData, SimulationBroker
from backtest.optimize import periods
from backtest.runner import Backtester
from backtest.spot_simulation import SpotBacktester
from config.settings import SettingsManager
from engine.risk import RiskManager
from indicators.features import add_indicators
from strategy.families import FAMILIES, entry_signals


def markets(config):
    selected = config["BACKTEST"]["COMPARISON_MARKET"]
    return ("futures", "spot") if selected == "both" else (selected,)


def prepare(config, market, symbol, period):
    """Build features using only bars before this period's exclusive end."""
    start, end = periods(config)[period]
    settings = config["BACKTEST"]
    source = HistoricalData(market, settings["DATA_SOURCE"])
    step = pd.Timedelta(config["INTERVAL"])
    raw = source.latest_df(symbol, config["INTERVAL"])
    # Anchor the shared lookback to the study end, independent of later archive updates.
    if settings.get("END"):
        raw = raw.loc[raw.index < pd.Timestamp(settings["END"])]
    if settings.get("LIMIT"):
        raw = raw.tail(settings["LIMIT"])
    if end:
        raw = raw.loc[raw.index < pd.Timestamp(end)]
    if raw.empty or (end and raw.index[-1] + step != pd.Timestamp(end)):
        raise ValueError(f"{market} {symbol} lacks history through the end of {period}")
    if not raw.index.to_series().diff().iloc[1:].eq(step).all():
        raise ValueError(f"{market} {symbol} has gaps. Update local history before comparison.")
    frame = add_indicators(raw)
    # Four lower bars per higher bar, 50 complete higher bars, plus alignment.
    warmup = max(config["LOOKBACK"], 203)
    first = int(frame.index.searchsorted(pd.Timestamp(start))) if start else warmup
    if first < warmup or len(frame) < first + 2:
        raise ValueError(f"Insufficient {market} {symbol} history for {period}. Check warmup, LIMIT and dates.")
    return frame, first, entry_signals(frame, config["INTERVAL"])


def evaluate(job):
    config, market, symbol, period, families, policies = job
    frame, first, entries = prepare(config, market, symbol, period)
    settings = config["BACKTEST"].copy()
    if period == "double_cost":
        for key in ("TAKER_FEE", "SLIPPAGE_BPS"):
            settings[key] *= 2
    local = dict(config, SYMBOL=symbol, BACKTEST=settings)
    broker = SimulationBroker(local, market)
    if market == "spot":
        tester = SpotBacktester(broker, None, None, local)
    else:
        tester = Backtester(RiskManager(broker), broker, None, None, local)
    rows = []
    for family in families:
        for policy in policies:
            trades, curve = tester.simulate_signals(frame, first, entries[family], policy)
            rows.append(dict(market=market, symbol=symbol, period=period, family=family, policy=policy,
                             first_bar=str(frame.index[first]), last_bar=str(frame.index[-1]),
                             bars=len(frame) - first, partial_fills=sum("partial_qty" in t for t in trades),
                             **(metrics(trades, curve) | summarize(trades))))
    return rows


def compare(config, run_jobs, families=FAMILIES, policies=POLICIES):
    periods(config)
    for chosen, allowed in ((families, FAMILIES), (policies, POLICIES)):
        if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(allowed):
            raise ValueError(f"Choose distinct values from {', '.join(allowed)}")
    # Fix the entire grid up front. No test result selects a policy or alters a parameter.
    rows = []
    bounds = {}
    for stage in (("train", "validation"), ("holdout", "double_cost")):
        jobs = [(config, market, symbol, period, families, policies)
                for period in stage for market in markets(config) for symbol in config["SYMBOL"]]
        for batch in run_jobs(evaluate, jobs):
            first = batch[0]
            window = first["first_bar"], first["last_bar"]
            if bounds.setdefault(first["period"], window) != window:
                raise ValueError("Unequal evaluation dates across pairs. Set common START and END dates.")
            rows.extend(batch)
    return rows


def cell(rows):
    return f"{fmean(r['return'] for r in rows):+.2%}"


def report(config, rows, families, policies):
    windows = periods(config)
    settings = config["BACKTEST"]
    reference = "atr" if "atr" in policies else policies[0]
    lines = [
        f"# Strategy study · {config['INTERVAL']} candles", "",
        f"Independent {settings['INITIAL_BALANCE']:,} USDT accounts for {', '.join(config['SYMBOL'])}. "
        f"Fee {settings['TAKER_FEE']:.3%} and slippage {settings['SLIPPAGE_BPS']} bps per fill.",
        f"Training starts {windows['train'][0] or 'after warmup'}. Validation begins {windows['validation'][0]}. "
        f"Holdout begins {windows['holdout'][0]} and ends "
        f"{'before ' + windows['holdout'][1] if windows['holdout'][1] else 'at the last available close'}. "
        "Each window starts flat. Double costs repeats the holdout with twice the fees and slippage.",
        "", "Returns are equal-weight means across independent pairs. Drawdown is the worst single-pair "
        "holdout drawdown. Trades are summed. All rules were fixed before evaluation. "
        "Comparing many combinations can produce chance winners.", "",
        "Entries use completed candles and fill at the next open. Spot allows longs only. "
        "The ATR reference uses a stop 1.5 ATR away and a target at twice the initial risk. "
        "No profile or trading preference is changed.", "",
    ]
    for market in markets(config):
        subset = [r for r in rows if r["market"] == market]
        lines.extend([f"## {market.title()}", "",
                      f"### Holdout returns by pair · `{reference}` exit", "",
                      "| Entry | " + " | ".join(config["SYMBOL"]) + " |",
                      "|---|" + "---:|" * len(config["SYMBOL"])])
        for family in families:
            pair_rows = {r["symbol"]: r for r in subset if r["family"] == family and
                         r["policy"] == reference and r["period"] == "holdout"}
            cells = [f"{pair_rows[s]['return']:+.2%}" for s in config["SYMBOL"]]
            lines.append(f"| {family} | " + " | ".join(cells) + " |")
        lines.extend(["", "### Entry and exit comparison", "",
                      "| Entry | Exit | Training | Validation | Holdout | Double costs | Worst drawdown | "
                      "Profitable pairs | Trades |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|"])
        for family in families:
            for policy in policies:
                chosen = [r for r in subset if r["family"] == family and r["policy"] == policy]
                groups = {p: [r for r in chosen if r["period"] == p] for p in windows}
                test = groups["holdout"]
                cells = [family, policy, *(cell(group) for group in groups.values()),
                         f"{max(r['drawdown'] for r in test):.2%}",
                         f"{sum(r['return'] > 0 for r in test)}/{len(test)}", str(sum(r["trades"] for r in test))]
                lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", "### Holdout trade analytics", "",
                      "Profit factor pools positive and negative net trades across pairs. "
                      "Expectancy is mean net profit in units of the initial stop risk. "
                      "MAE and MFE are mean excursions in those same units.", "",
                      "| Entry | Exit | Trades | Win rate | Profit factor | Expectancy | MAE | MFE |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for family in families:
            for policy in policies:
                test = [r for r in subset if r["family"] == family and r["policy"] == policy
                        and r["period"] == "holdout"]
                n = sum(r["trades"] for r in test)
                loss = sum(r["gross_loss"] for r in test)
                profit = sum(r["gross_profit"] for r in test)
                factor = f"{profit / loss:.2f}" if loss else ("∞" if profit else "—")
                win_rate = f"{sum(r['wins'] for r in test) / n:.1%}" if n else "—"
                cells = [family, policy, str(n), win_rate, factor]
                for key in ("expectancy_r", "avg_mae_r", "avg_mfe_r"):
                    total = sum(r[key] * r["trades"] for r in test if r["trades"])
                    cells.append(f"{total / n:.3f}" if n else "—")
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def run_study(config, workers=2, families=FAMILIES, policies=POLICIES):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = compare(config, pool.map, families, policies)
    text = report(config, rows, families, policies)
    if config["BACKTEST"]["SAVE_RESULTS"]:
        results = {"families": families, "policies": policies, "runs": rows}
        save_experiment(config, "strategy-study", markets(config), results, text, table=rows)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overrides", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    parser.add_argument("--exits", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--save-results", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        config = SettingsManager().load(args.overrides).for_strategy_study()
        if args.save_results:
            config["BACKTEST"]["SAVE_RESULTS"] = True
        text = run_study(config, args.workers, args.families, args.exits)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        print(text)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
