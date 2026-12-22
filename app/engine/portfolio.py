"""Shared admission control for one futures supervisor, including in-flight orders."""

import math
from dataclasses import dataclass
from threading import Lock

from engine.precision import floor_step


@dataclass(frozen=True)
class Exposure:
    risk: float
    margin: float


class Portfolio:
    def __init__(self, settings, *, risk_by_symbol=None, fee=0.0004, slippage=0.0005):
        self.max_positions = settings.get("MAX_POSITIONS", 2)
        self.max_risk = settings.get("MAX_PORTFOLIO_RISK", 0.04)
        self.max_margin = settings.get("MAX_MARGIN_FRACTION", 0.50)
        self.per_trade = settings["RISK_PER_TRADE"]
        self.leverage = settings["MAX_LEVERAGE"]
        self.fee = fee
        self.slippage = slippage
        if type(self.max_positions) is not int or self.max_positions < 1:
            raise ValueError("MAX_POSITIONS must be a positive integer")
        if type(self.leverage) is not int or self.leverage < 1:
            raise ValueError("MAX_LEVERAGE must be a positive integer")
        if not (0 < self.per_trade <= self.max_risk <= 1 and 0 < self.max_margin <= 1):
            raise ValueError("Invalid per-trade, portfolio risk or margin fraction")
        self._risk_by_symbol = dict(risk_by_symbol or {})
        for symbol, fraction in self._risk_by_symbol.items():
            if type(fraction) not in (int, float) or not 0 < fraction <= self.per_trade:
                raise ValueError(f"Invalid risk limit for {symbol}")
        self._lock = Lock()
        self._held = {}

    @property
    def reservations(self):
        with self._lock:
            return dict(self._held)

    def _unit(self, price, stop, pending):
        # Include entry slippage only before execution. Keep the stop-gap buffer
        # and estimated exit slippage in both the pending and filled exposure.
        costs = max(price * (1 + self.slippage) if pending else price, stop) * (2 * self.fee + self.slippage)
        if pending:
            costs += price * self.slippage * 1.1
        return Exposure(abs(price - stop) * 1.1 + costs, price / self.leverage + costs)

    def reserve(self, symbol, equity, available, price, stop, qty, filters, *, pending=True):
        """Round down to remaining capacity and atomically claim it before submission."""
        if not all(math.isfinite(x) and x > 0 for x in (equity, available, price, stop, qty)):
            return 0.0
        unit = self._unit(price, stop, pending)
        with self._lock:
            if symbol in self._held or len(self._held) >= self.max_positions:
                return 0.0
            used_risk = sum(x.risk for x in self._held.values())
            used_margin = sum(x.margin for x in self._held.values())
            per_trade = self._risk_by_symbol.get(symbol, self.per_trade)
            risk_left = min(equity * per_trade, equity * self.max_risk - used_risk)
            # Also debit local reservations against free collateral. Conservative
            # when Binance has already reflected a fill in availableBalance.
            margin_left = min(available, equity * self.max_margin) - used_margin
            if min(risk_left, margin_left) <= 0:
                return 0.0
            step = filters.get("marketStepSize", filters["stepSize"])
            size = floor_step(min(qty, risk_left / unit.risk, margin_left / unit.margin), step)
            if size <= 0 or size < filters["minQty"] or size * price < filters.get("minNotional", 0):
                return 0.0
            self._held[symbol] = Exposure(size * unit.risk, size * unit.margin)
            return size

    def confirm(self, symbol, price, stop, qty):
        """Keep the actual fill reserved even when it requires emergency closure."""
        unit = self._unit(price, stop, pending=False)
        actual = Exposure(qty * unit.risk, qty * unit.margin)
        with self._lock:
            reserved = self._held[symbol]
            self._held[symbol] = actual
            if actual.risk > reserved.risk + 1e-9 or actual.margin > reserved.margin + 1e-9:
                raise RuntimeError(f"{symbol}: fill exceeds reserved exposure")

    def release(self, symbol):
        with self._lock:
            self._held.pop(symbol, None)
