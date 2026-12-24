"""Local UTC reports. Attribute the full trade result to its final exit."""

from collections import Counter
from datetime import timedelta
import json

from backtest.analytics import summarize
from paper import journal


def require_account(db, name):
    state = journal.account(db, name)
    if state is None:
        raise ValueError(f"Unknown paper account {name!r}")
    return state


def describe(config):
    strategy = config["profile"] or f"{config['family']} / {config['policy']}"
    return f"{config['market']} {config['SYMBOL']} {config['INTERVAL']} · {strategy}"


def status(state):
    return (f"{state['name']} · {describe(json.loads(state['config']))} · {state['observed']} UTC · "
            f"mark {state['mark']:g} · balance {state['balance']:.2f} · equity {state['equity']:.2f} USDT")


def history(db, name, limit=20):
    lines = [status(require_account(db, name)), "Recent signal decisions (UTC)"]
    for row in db.execute("SELECT * FROM signals WHERE account=? ORDER BY time DESC LIMIT ?", (name, limit)):
        lines.append(f"{row['time']}  {row['side'] or '-'}  {row['status']}  {row['reason']}  "
                     f"open {row['quote']:g}  stop {row['stop']}  target {row['target']}")
    lines.append("Recent trades (UTC)")
    for row in db.execute("SELECT * FROM trades WHERE account=? ORDER BY id DESC LIMIT ?", (name, limit)):
        outcome = (f"{row['exit_time']} {row['reason']} @ {row['exit_price']:g}  net {row['pnl']:+.4f} USDT"
                   if row["exit_time"] else f"open  stop {row['stop']:g}  target {row['target']:g}")
        lines.append(f"{row['entry_time']}  {row['side']} {row['qty']:g} @ {row['entry']:g}  {outcome}")
    return "\n".join(lines)


def report(db, name, day, period):
    if period not in ("daily", "weekly"):
        raise ValueError("Choose daily or weekly")
    start = day if period == "daily" else day - timedelta(days=day.weekday())
    end = start + timedelta(days=1 if period == "daily" else 7)
    params = (name, start.isoformat(), end.isoformat())
    with db:
        db.execute("BEGIN")
        state = require_account(db, name)
        baseline = json.loads(state["baseline"])
        trades = db.execute("""SELECT exit_time,details FROM trades WHERE account=? AND exit_time IS NOT NULL
                               ORDER BY exit_time,id""", (name,)).fetchall()
        decisions = db.execute("""SELECT status,reason,COUNT(*) AS n FROM signals
                                  WHERE account=? AND time>=? AND time<? GROUP BY status,reason""", params).fetchall()
        fills = db.execute("""SELECT COUNT(*),COALESCE(SUM(fee),0) FROM fills JOIN trades ON trades.id=fills.trade_id
                              WHERE account=? AND time>=? AND time<?""", params).fetchone()

    all_trades = [json.loads(row["details"]) for row in trades]
    window = summarize([trade for row, trade in zip(trades, all_trades)
                        if params[1] <= row["exit_time"] < params[2]])
    lifetime = summarize(all_trades)
    counts = Counter()
    rejected = []
    for decision, reason, n in decisions:
        counts[decision] += n
        if decision == "rejected":
            rejected.append(f"{reason} {n}")

    lines = [
        f"# {period.title()} paper report · {start} through {end - timedelta(days=1)} UTC",
        f"Latest account snapshot · {status(state)}",
        f"Decisions · {counts['filled']} filled, {counts['flat']} flat, {counts['rejected']} rejected",
        f"Period fills · {fills[0]} including partials · fees paid {fills[1]:.4f} USDT",
    ]
    if rejected:
        lines.append("Rejected entries · " + ", ".join(rejected))
    if "unavailable" in baseline:
        lines.append(f"Historical comparison unavailable · {baseline['unavailable']}")
    else:
        lines.append(f"Historical reference · {baseline['source']} · "
                     f"{baseline['start']} to {baseline['end']} exclusive UTC")
    lines.extend(["", "| Closed trades | Period | All paper | Historical |",
                  "|---|---:|---:|---:|"])
    for label, key, fmt in (
        ("Count", "trades", "d"), ("Net P&L (USDT)", "net_pnl", "+.4f"),
        ("Win rate", "win_rate", ".1%"), ("Profit factor", "profit_factor", ".2f"),
        ("Expectancy (USDT)", "expectancy", "+.4f"), ("Expectancy (R)", "expectancy_r", "+.3f"),
        ("Longest losing streak", "max_consecutive_losses", "d"),
    ):
        values = [format(s[key], fmt) if s.get(key) is not None else "—" for s in (window, lifetime, baseline)]
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    lines.extend(["", "Net results include all fees and partial fills at final exit. "
                  "Compare per-trade metrics across samples of different sizes."])
    if lifetime["expectancy_r"] is not None and baseline.get("expectancy_r") is not None:
        delta = lifetime["expectancy_r"] - baseline["expectancy_r"]
        lines.append(f"All paper minus historical expectancy · {delta:+.3f} R per trade")
    return "\n".join(lines)
