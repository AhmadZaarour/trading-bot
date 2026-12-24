"""Local records for offline simulations and comparisons."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from backtest.analytics import analytics_rows, analyze, format_analytics
from backtest.offline import history_path
from strategy.profiles import parse_profiles, registry


ROOT = Path(__file__).resolve().parents[2] / "experiments"


def metrics(trades, curve):
    equity = np.asarray(curve, dtype=float)
    return {
        "trades": len(trades),
        "return": float(equity[-1] / equity[0] - 1),
        "drawdown": float((1 - equity / np.maximum.accumulate(equity)).max()),
        "final_balance": float(equity[-1]),
        "wins": sum(1 for trade in trades if trade["pnl"] > 0),
    }


def history_hashes(config, markets):
    def digest(source, market):
        return hashlib.sha256(history_path(source, market).read_bytes()).hexdigest()

    if isinstance(config["SYMBOL"], list):
        return {m: {s: digest(dict(config, SYMBOL=s), m) for s in config["SYMBOL"]} for m in markets}
    return {m: digest(config, m) for m in markets}


def save_experiment(config, kind, markets, results, report, *, tester=None, table=None):
    """Publish the directory only after every file has been written successfully."""
    ROOT.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    catalog = registry(parse_profiles(config.get("custom_profiles", {})))
    record = {
        "created_utc": now.isoformat(), "kind": kind, "results": results,
        "profiles": {m: {name: profile.to_dict() for name, profile in catalog[m].items()} for m in markets},
        "data_sha256": history_hashes(config, markets),
    }
    with TemporaryDirectory(dir=ROOT, prefix=".pending-") as temp:
        path = Path(temp) / f"{now:%Y%m%dT%H%M%S.%fZ}-{kind}"
        path.mkdir()
        (path / "settings.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        (path / "results.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (path / "report.md").write_text(report, encoding="utf-8")
        if table is not None:
            pd.DataFrame(table).to_csv(path / "study.csv", index=False)
        if tester is not None:
            trades = pd.DataFrame(tester.trades) if tester.trades else pd.DataFrame(
                columns=["symbol", "entry_time", "exit_time", "side", "entry", "exit_price", "qty", "pnl",
                         "exit_reason", "signal_time", "regime", "entry_hour_utc", "entry_weekday_utc",
                         "initial_risk", "risk_fraction", "net_r", "mae", "mfe", "mae_pct", "mfe_pct",
                         "mae_r", "mfe_r", "quote_pnl", "slippage_cost", "fees"])
            trades.to_csv(path / "trades.csv", index=False)
            pd.DataFrame(analytics_rows(results["analytics"])).to_csv(path / "analytics.csv", index=False)
            # The opening balance precedes the first simulated close.
            equity = pd.DataFrame({"candle_open_utc": [None, *tester.bar_times], "equity": tester.equity_curve})
            equity.to_csv(path / "equity.csv", index=False)
        destination = ROOT / path.name
        path.rename(destination)
    print(f"Saved experiment to {destination}")
    return destination


def save_backtest(config, market, tester):
    result = metrics(tester.trades, tester.equity_curve)
    result.update(first_bar=str(tester.bar_times[0]), last_bar=str(tester.bar_times[-1]),
                  profile=config["strategy"][market])
    report = (
        f"# {market.title()} backtest · {config['SYMBOL']} {config['INTERVAL']}\n\n"
        f"Profile `{result['profile']}` ran from {result['first_bar']} through {result['last_bar']} UTC.\n\n"
        "| Trades | Wins | Return | Maximum drawdown | Final USDT |\n"
        "|---:|---:|---:|---:|---:|\n"
        f"| {result['trades']} | {result['wins']} | {result['return']:+.2%} | "
        f"{result['drawdown']:.2%} | {result['final_balance']:,.2f} |\n"
    )
    result["analytics"] = analyze(tester.trades)
    report += "\n" + format_analytics(result["analytics"])
    return save_experiment(config, market, [market], result, report, tester=tester)


def portfolio_report(config, market, tester):
    result = metrics(tester.trades, tester.equity_curve)
    result.update(first_bar=str(tester.bar_times[0]), last_bar=str(tester.bar_times[-1]),
                  peak_positions=tester.peak_positions, symbols={})
    lines = [
        f"# {market.title()} portfolio · {config['INTERVAL']}", "",
        f"{result['first_bar']} through {result['last_bar']} UTC · {len(tester.bar_times)} shared bars",
        f"Starting balance {tester.initial_balance:,.2f} USDT · Final balance {result['final_balance']:,.2f} USDT",
        f"Return {result['return']:+.2%} · Maximum drawdown {result['drawdown']:.2%} · "
        f"{result['trades']} trades · Peak positions {tester.peak_positions}", "",
        "| Pair in fill order | Profile | Trades | Wins | Unfilled signals | Net P&L (USDT) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for symbol in tester.symbols:
        trades = [t for t in tester.trades if t["symbol"] == symbol]
        wins = sum(t["pnl"] > 0 for t in trades)
        pnl = sum(t["pnl"] for t in trades)
        unfilled = tester.unfilled[symbol]
        profile = tester.profiles[symbol]
        result["symbols"][symbol] = dict(profile=profile, trades=len(trades), wins=wins,
                                         unfilled=unfilled, pnl=pnl)
        lines.append(f"| {symbol} | {profile} | {len(trades)} | {wins} | {unfilled} | {pnl:+,.2f} |")
    lines.extend(["", "Unfilled signals include invalid opening prices, order filters and portfolio limits."])
    result["analytics"] = analyze(tester.trades)
    report = "\n".join(lines) + "\n\n" + format_analytics(result["analytics"])
    if config["BACKTEST"].get("SAVE_RESULTS"):
        save_experiment(config, f"{market}-portfolio", [market], result, report, tester=tester)
    return report


def saved_reports():
    if not ROOT.is_dir():
        return []
    return sorted((p for p in ROOT.glob("*/report.md") if not p.parent.name.startswith(".")), reverse=True)
