"""Descriptive analytics of filled, closed trades. No decisions depend on this module."""

from calendar import day_name
from collections import defaultdict
from math import fsum

from backtest.conditions import classify


def trade_details(trade, frame, exit_i, exit_quote):
    """Measure only prices observed while the position could still be open."""
    first = trade["entry_i"]
    entry, qty = trade["entry"], trade["qty"]
    direction = 1 if trade["side"] == "long" else -1
    initial_risk = trade["risk_per_unit"] * qty
    entry_quote = float(frame["open"].iloc[first])
    # Stop/target candles have ambiguous paths. The open and trigger (or gap
    # open) are known, but either extreme could have occurred after the exit.
    protective = trade["exit_reason"] in ("stop", "target", "dynamic")
    stop = exit_i if protective else exit_i + 1
    full = frame.iloc[first:stop]
    opening = float(frame["open"].iloc[exit_i])
    low, high = min(opening, exit_quote), max(opening, exit_quote)
    if not full.empty:
        low = min(low, float(full["low"].min()))
        high = max(high, float(full["high"].max()))
    moves = (direction * (low - entry), direction * (high - entry))
    adverse, favorable = max(0., -min(moves)), max(0., max(moves))
    quote_pnl = direction * (exit_quote - entry_quote) * qty
    if "partial_qty" in trade:
        quote_pnl += direction * (trade["partial_quote"] - exit_quote) * trade["partial_qty"]
    timestamp = trade["entry_time"]
    return {
        "signal_time": frame.index[first - 1],
        "regime": classify(frame, first - 1) or "unknown",
        "entry_hour_utc": timestamp.hour,
        "entry_weekday_utc": day_name[timestamp.weekday()],
        "initial_risk": initial_risk,
        "risk_fraction": initial_risk / trade["sizing_balance"],
        "net_r": trade["pnl"] / initial_risk,
        "mae": adverse * qty, "mfe": favorable * qty,
        "mae_pct": 100 * adverse / entry, "mfe_pct": 100 * favorable / entry,
        "mae_r": adverse * qty / initial_risk, "mfe_r": favorable * qty / initial_risk,
        "quote_pnl": quote_pnl,
        "slippage_cost": quote_pnl - trade["gross_pnl"],
        "fees": trade["entry_fee"] + trade["exit_fee"],
    }


def summarize(trades):
    """All cash measures use USDT. Ratios with no denominator are undefined."""
    n = len(trades)
    wins = [t["pnl"] for t in trades if t["pnl"] > 0]
    losses = [-t["pnl"] for t in trades if t["pnl"] < 0]
    profit, loss = fsum(wins), fsum(losses)
    streak = longest = 0
    for trade in trades:
        streak = streak + 1 if trade["pnl"] < 0 else 0
        longest = max(streak, longest)

    def total(key):
        return fsum(t[key] for t in trades)

    def mean(key):
        return total(key) / n if n else None

    risk = total("initial_risk")
    return {
        "trades": n, "wins": len(wins), "losses": len(losses),
        "breakevens": n - len(wins) - len(losses),
        "win_rate": len(wins) / n if n else None,
        "gross_profit": profit, "gross_loss": loss, "net_pnl": total("pnl"),
        "profit_factor": profit / loss if loss else None,
        "expectancy": mean("pnl"), "expectancy_r": mean("net_r"),
        "avg_win": profit / len(wins) if wins else None,
        "avg_loss": loss / len(losses) if losses else None,
        "max_consecutive_losses": longest,
        "avg_initial_risk": mean("initial_risk"), "avg_risk_fraction": mean("risk_fraction"),
        "risk_weighted_r": total("pnl") / risk if risk else None,
        "avg_bars": mean("bars_open"), "reached_1r": sum(t["mfe_r"] >= 1 for t in trades),
        "quote_pnl": total("quote_pnl"), "slippage_cost": total("slippage_cost"), "fees": total("fees"),
        **{f"avg_{k}": mean(k) for k in ("mae", "mfe", "mae_pct", "mfe_pct", "mae_r", "mfe_r")},
        **{f"max_{k}": max((t[k] for t in trades), default=None) for k in ("mae_r", "mfe_r")},
    }


GROUPS = {
    "side": "Direction", "regime": "Regime at signal", "exit_reason": "Exit reason",
    "result": "Trade outcome", "symbol": "Pair", "entry_hour_utc": "Entry hour (UTC)",
    "entry_weekday_utc": "Entry weekday (UTC)",
}


def analyze(trades):
    # Stable for simultaneous exits, in simulation processing order.
    ordered = sorted(trades, key=lambda t: t["exit_time"])
    result = {"overall": summarize(ordered)}
    for field in GROUPS:
        buckets = defaultdict(list)
        for trade in ordered:
            buckets[trade[field]].append(trade)
        keys = sorted(buckets, key=list(day_name).index if field == "entry_weekday_utc" else None)
        result[field] = {str(key): summarize(buckets[key]) for key in keys}
    return result


def analytics_rows(analysis):
    yield {"group": "overall", "value": "all", **analysis["overall"]}
    for field in GROUPS:
        for key, stats in analysis[field].items():
            yield {"group": field, "value": key, **stats}


def _factor(stats):
    value = stats["profit_factor"]
    if value is None:
        return "∞" if stats["gross_profit"] else "—"
    return f"{value:.2f}"


def format_analytics(analysis):
    stats = analysis["overall"]
    if not stats["trades"]:
        return "## Trade analytics\n\nNo closed trades.\n"
    lines = [
        "## Trade analytics", "",
        f"Profit factor **{_factor(stats)}** · Expectancy **{stats['expectancy']:+.2f} USDT** "
        f"({stats['expectancy_r']:+.3f} R) · Longest losing streak **{stats['max_consecutive_losses']}**",
        "",
        f"Quote P&L {stats['quote_pnl']:+,.2f} USDT less slippage {stats['slippage_cost']:,.2f} "
        f"and fees {stats['fees']:,.2f} gives net P&L {stats['net_pnl']:+,.2f} USDT.",
        f"Mean initial risk {stats['avg_initial_risk']:.2f} USDT ({stats['avg_risk_fraction']:.2%} "
        f"of sizing balance). Risk-weighted return {stats['risk_weighted_r']:+.3f} R.",
        "",
        f"Mean adverse excursion (MAE) {stats['avg_mae_r']:.2f} R · "
        f"Mean favorable excursion (MFE) {stats['avg_mfe_r']:.2f} R · "
        f"Mean holding period {stats['avg_bars']:.1f} bars",
        "",
        "R is initial stop risk. PF is profit factor after costs. "
        "For stop and target exits, the final candle contributes only its open and exit quote. "
        "The 1R column counts trades that moved at least 1R in favor.",
    ]
    for field, title in GROUPS.items():
        buckets = analysis[field]
        if len(buckets) == 1 and field == "symbol":
            continue
        lines.extend(["", f"### {title}", "",
                      "| Group | Trades | Win % | PF | Net USDT | USDT/trade | R/trade | MAE | MFE | 1R |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for label, row in buckets.items():
            if field == "entry_hour_utc":
                label = f"{int(label):02d}:00"
            lines.append(f"| {label} | {row['trades']} | {row['win_rate']:.1%} | {_factor(row)} "
                         f"| {row['net_pnl']:+,.2f} | {row['expectancy']:+.2f} | {row['expectancy_r']:+.3f} "
                         f"| {row['avg_mae_r']:.2f} | {row['avg_mfe_r']:.2f} | {row['reached_1r']} |")
    return "\n".join(lines) + "\n"
