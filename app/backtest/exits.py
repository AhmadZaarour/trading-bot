"""Offline exit policies. Stop changes use completed bars and apply from the next open."""

from decimal import Decimal

from engine.precision import floor_step


POLICIES = ("fixed_rr", "atr", "trailing", "break_even", "partial", "dynamic")


def bracket(policy, side, fill, atr):
    if policy not in POLICIES:
        raise ValueError(f"Unknown exit policy {policy}")
    distance = fill * .01 if policy == "fixed_rr" else 1.5 * atr
    sign = 1 if side == "long" else -1
    return {"signal": side, "entry": fill, "sl": fill - sign * distance, "tp": fill + sign * 2 * distance}


def _tighten(trade, price, tick):
    price = floor_step(price, tick)
    choose = max if trade["side"] == "long" else min
    trade["sl"] = choose(trade["sl"], price)


def _partial(tester, trade, price, time, filters):
    """Realize one legal lot at 1R. Retain initial qty and risk for trade-level analytics."""
    qty = floor_step(trade["qty"] / 2, filters["stepSize"])
    remaining = float(Decimal(str(trade["qty"])) - Decimal(str(qty)))
    if (min(qty, remaining) < filters["minQty"] or qty * price < filters["minNotional"]
            or remaining * min(trade["sl"], trade["tp"]) < filters["minNotional"]):
        return
    fill = tester._apply_slippage(price, trade["side"], is_entry=False)
    sign = 1 if trade["side"] == "long" else -1
    gross = sign * (fill - trade["entry"]) * qty
    fee = tester._calc_fee(fill, qty)
    tester.balance += gross - fee
    trade.update(partial_qty=qty, remaining_qty=remaining, partial_price=fill, partial_quote=price,
                 partial_time=time, partial_gross=gross, partial_fee=fee)


def manage_exit(tester, policy, trade, row, last, filters, *, completed=True):
    long = trade["side"] == "long"
    sign = 1 if long else -1
    opening = float(row["open"])
    at_open = sign * (opening - trade["sl"]) <= 0 or sign * (opening - trade["tp"]) >= 0
    if trade.get("exit_next_open") and not at_open:
        return opening, "dynamic"
    price, reason = tester._resolve_exit(trade, row, last)
    one_r = trade["entry"] + sign * trade["risk_per_unit"]
    extreme = float(row["high"] if long else row["low"])
    if policy == "partial" and "partial_qty" not in trade:
        trigger = floor_step(one_r, filters["tickSize"])
        # A gap through 1R is known before any later stop. Otherwise the
        # existing stop-first rule applies to ambiguous intrabar paths.
        if sign * (trigger - trade["entry"]) > 0:
            if sign * (opening - trigger) >= 0:
                _partial(tester, trade, opening, row.name, filters)
            elif reason != "stop" and sign * (extreme - trigger) >= 0:
                _partial(tester, trade, trigger, row.name, filters)
    if reason is not None or not completed:
        return price, reason
    if policy == "trailing":
        _tighten(trade, extreme - sign * 1.5 * float(row["atr"]), filters["tickSize"])
    elif policy == "break_even" and sign * (extreme - one_r) >= 0:
        _tighten(trade, trade["entry"], filters["tickSize"])
    elif policy == "dynamic" and sign * (row["close"] - row["ema_20"]) < 0:
        trade["exit_next_open"] = True
    return None, None
