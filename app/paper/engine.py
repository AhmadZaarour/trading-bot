"""One forward-only virtual account. The only broker is SimulationBroker."""

import math

import pandas as pd

from backtest.exits import bracket, manage_exit
from indicators.features import add_indicators
from paper import feed, journal
from paper.account import benchmark, simulator
from strategy.families import entry_signals


def _advance(db, name, tester, policy, trade, frame, i, filters, time, completed):
    """Apply protective fills even during polling. Only a close advances the holding clock."""
    if trade is None:
        return None
    if completed:
        trade["bars_open"] += 1
    had_partial = "partial_qty" in trade
    price, reason = manage_exit(tester, policy, trade, frame.iloc[i], False, filters, completed=completed)
    partial = not had_partial and "partial_qty" in trade
    if reason:
        if not completed:
            trade["bars_open"] += 1
        trade["exit_reason"] = reason
        tester._close_trade(trade, price, frame, i)
        trade.update(exit_bar=trade["exit_time"], exit_time=time)
    if completed or partial or reason:
        journal.checkpoint(db, name, trade, time, partial, bool(reason))
    return None if reason else trade


def _signal(tester, frame, i, directions, policy, opening):
    if directions is None:
        return tester.strategy.test_evaluate(frame.iloc[:i + 1], i) or {}
    direction = directions.iloc[i]
    if not direction:
        return {}
    side = "long" if direction > 0 else "short"
    fill = tester._apply_slippage(opening, side, is_entry=True)
    return bracket(policy, side, fill, float(frame["atr"].iloc[i]))


def _decision(tester, signal, trade, fresh, row, filters):
    side = signal.get("signal")
    if not side:
        return trade, "flat", "no_signal"
    if side not in tester.sides:
        return trade, "rejected", "unsupported_side"
    if trade is not None:
        return trade, "rejected", "position_open"
    if not fresh:
        return None, "rejected", "stale_signal"
    if tester.balance <= 0:
        return None, "rejected", "no_capital"
    if any(not isinstance(signal.get(k), (int, float)) or not math.isfinite(signal[k]) or signal[k] <= 0
           for k in ("entry", "sl", "tp")):
        return None, "rejected", "invalid_levels"
    opened = tester._open_trade(signal, row, 0, filters, tester.symbol, tester.balance)
    if opened is None:
        return None, "rejected", tester.rejection_reason
    return opened, "filled", "simulated"


def _process(db, name, config, state, frame, now, grace):
    tester = simulator(config)
    tester.balance = state["balance"]
    filters = tester.broker.get_filters(tester.symbol)
    trade = journal.position(db, name)
    closed = frame.iloc[:-1]
    cursor = pd.Timestamp(state["last_bar"]) if state["last_bar"] else None
    first = len(closed) - 1 if cursor is None else closed.index.searchsorted(cursor, side="right")
    if cursor is not None and cursor not in closed.index:
        raise ValueError("Missing paper checkpoint in public history. Fetch older candles to resume.")
    if first < config["LOOKBACK"]:
        raise ValueError("Missing warmup before the paper checkpoint")
    if trade:
        if trade["entry_time"] not in frame.index:
            raise ValueError("Missing entry candle for open paper position")
        trade["entry_i"] = int(frame.index.get_loc(trade["entry_time"]))
    policy = config["policy"]
    directions = None
    if config["family"] and first < len(closed):
        directions = entry_signals(closed, tester.interval)[config["family"]]

    for i in range(first, len(closed)):
        opening = frame.iloc[i + 1]
        decision_time = opening.name
        trade = _advance(db, name, tester, policy, trade, frame, i, filters,
                         decision_time - pd.Timedelta(milliseconds=1), True)
        signal = _signal(tester, closed, i, directions, policy, float(opening["open"]))
        fresh = i == len(closed) - 1 and now - decision_time <= grace
        trade, status, reason = _decision(tester, signal, trade, fresh, opening, filters)
        db.execute("INSERT INTO signals VALUES (?,?,?,?,?,?,?,?)",
                   (name, str(decision_time), signal.get("signal"), status, reason,
                    float(opening["open"]), signal.get("sl"), signal.get("tp")))
        if status == "filled":
            trade.update(entry_i=i + 1, initial_sl=trade["sl"], exit_policy=policy)
            journal.open_position(db, name, trade)

    # A forming bar may only trigger already-armed protection. Never use it for signals.
    trade = _advance(db, name, tester, policy, trade, frame, len(frame) - 1, filters, now, False)
    mark = float(frame["close"].iloc[-1])
    equity = tester.balance + (tester._unrealized(trade, mark) if trade else 0.)
    db.execute("UPDATE accounts SET balance=?,equity=?,last_bar=?,observed=?,mark=? WHERE name=?",
               (tester.balance, equity, str(closed.index[-1]), str(now), mark, name))


def process(db, name, config, raw, now):
    """Commit a whole snapshot or none of it, including any recovered exits."""
    journal.validate_name(name)
    feed.validate(raw, config, now)
    closed = add_indicators(raw.iloc[:-1])
    if len(closed) <= config["LOOKBACK"] or not closed.index.equals(raw.index[-len(closed)-1:-1]):
        raise ValueError("Incomplete indicator history. Journal unchanged.")
    frame = pd.concat([closed, raw.iloc[-1:]])
    encoded = journal.encode(config)
    baseline = None
    if journal.account(db, name) is None:
        try:
            baseline = benchmark(config, raw.index[-1], raw)
        except (OSError, ValueError) as exc:
            baseline = {"unavailable": str(exc)}
    with db:
        db.execute("BEGIN IMMEDIATE")
        state = journal.account(db, name)
        if state is None:
            balance = config["BACKTEST"]["INITIAL_BALANCE"]
            db.execute("INSERT INTO accounts(name,created,config,baseline,balance,equity) VALUES (?,?,?,?,?,?)",
                       (name, str(now), encoded, journal.encode(baseline), balance, balance))
            state = journal.account(db, name)
        if state["config"] != encoded:
            raise ValueError("Different settings for this account. Resume its saved configuration or use a new name.")
        if state["observed"] and now < pd.Timestamp(state["observed"]):
            raise ValueError("Out-of-order snapshot. Journal unchanged.")
        step = pd.Timedelta(config["INTERVAL"])
        grace = min(pd.Timedelta(seconds=max(10, 2 * config["POLL_SECONDS"])), step / 2)
        _process(db, name, config, state, frame, now, grace)
        return journal.account(db, name)
