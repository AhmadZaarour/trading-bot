import logging
import math
import threading
import time

import pandas as pd
from requests.exceptions import RequestException

from indicators.features import add_indicators


log = logging.getLogger(__name__)


class Engine:
    """Single-symbol futures worker. Only the run thread changes exchange state."""

    def __init__(self, data, broker, risk, strategy, symbol, interval, lookback,
                 max_leverage, risk_per_trade, max_bars_per_trade, pol_seconds, *, stop_event=None, portfolio=None):
        self.portfolio = portfolio
        self.data = data
        self.broker = broker
        self.risk = risk
        self.strategy = strategy
        self.symbol = symbol
        self.interval = interval
        self.lookback = max(lookback, getattr(type(strategy), "min_raw_candles", 0))
        self.max_leverage = max_leverage
        self.risk_per_trade = risk_per_trade
        self.max_bars_per_trade = max_bars_per_trade
        self.poll_seconds = pol_seconds
        self.last_seen_close = None
        self.open_trade = None
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self._closing = False

    def run(self):
        log.info("%s: starting futures engine", self.symbol)
        try:
            while not self.stop_event.is_set():
                self._poll()
                self.stop_event.wait(self.poll_seconds)
        finally:
            self.stop_event.set()
            if self.open_trade is not None and not self._closing:
                self._close()
            log.info("%s: futures engine stopped", self.symbol)

    def stop(self):
        """Request shutdown. The worker handles any in-flight entry before exiting."""
        self.stop_event.set()

    def _release_trade(self):
        if self.portfolio is not None:
            self.portfolio.release(self.symbol)
        self.open_trade = None

    def _close(self):
        self._closing = True
        # Each retry reads the remaining exposure and can only reduce it.
        for attempt in range(3):
            try:
                self.broker.close_all_positions(self.symbol)
            except Exception:
                if attempt == 2:
                    log.critical("%s: shutdown unconfirmed. Check position and orders manually.",
                                 self.symbol, exc_info=True)
                    raise
                log.warning("%s: retrying close", self.symbol, exc_info=True)
                time.sleep(1)
            else:
                log.info("%s: position flat and exit cleanup complete", self.symbol)
                self._release_trade()
                self._closing = False
                return

    def _poll(self):
        # Reconcile on every poll, even when no new candle has closed.
        if self.open_trade is not None:
            amount = self.broker.get_position(self.symbol)["amt"]
            if not amount:
                self._close()
                return
            if not self.broker.exits_active(self.symbol):
                raise RuntimeError(f"{self.symbol}: incomplete protection")

        # Capture the cutoff before fetching so a boundary crossed during the
        # request cannot turn an unfinished snapshot into a completed candle.
        cutoff_ms = time.time_ns() // 1_000_000
        try:
            df = self.data.latest_df(self.symbol, self.interval, self.lookback + 1)
        except (ConnectionError, TimeoutError, RequestException):
            log.warning("%s: candle request failed, retrying next poll", self.symbol, exc_info=True)
            return
        if df.empty or self.stop_event.is_set():
            return
        df = df.loc[pd.to_numeric(df["close_time"]) < cutoff_ms].tail(self.lookback)
        if df.empty:
            return
        latest = df.index[-1]
        if self.last_seen_close is not None and latest <= self.last_seen_close:
            return
        self.last_seen_close = latest

        if self.open_trade is not None:
            self.open_trade["bars_open"] += 1
            if self.open_trade["bars_open"] >= self.max_bars_per_trade:
                self._close()
            return

        if len(df) < self.lookback:
            return
        features = add_indicators(df)
        if features.empty:
            return
        trade = self.strategy.evaluate(features)
        if trade and trade.get("signal") in ("long", "short"):
            self._enter(trade)

    def _enter(self, trade):
        symbol = self.symbol
        side = "BUY" if trade["signal"] == "long" else "SELL"
        filters = self.broker.get_filters(symbol)
        sl = self.broker.round_tick(trade["sl"], filters["tickSize"])
        tp = self.broker.round_tick(trade["tp"], filters["tickSize"])
        entry = float(trade["entry"])

        def valid_levels(price):
            if not all(math.isfinite(x) and x > 0 for x in (sl, price, tp)):
                return False
            return sl < price < tp if side == "BUY" else tp < price < sl

        if not valid_levels(entry) or self.stop_event.is_set():
            return
        self.broker.check_entry(symbol)
        self.risk.ensure_leverage(symbol, self.max_leverage)
        if self.portfolio is not None:
            equity, available = self.broker.get_funds()
        else:
            available = self.broker.get_balance()
        qty = self.risk.safe_position_size(
            entry, sl, available, filters, self.max_leverage, self.risk_per_trade
        )
        if qty <= 0 or self.stop_event.is_set():
            return

        if self.portfolio is not None:
            qty = self.portfolio.reserve(symbol, equity, available, entry, sl, qty, filters)
            if not qty:
                log.info("%s: insufficient portfolio capacity", symbol)
                return

        # Record ownership before submitting. A lost response can still mean a fill.
        # Any failure from here unwinds run() and attempts to flatten immediately.
        self.open_trade = {"symbol": symbol, "side": side, "bars_open": 0, "sl": sl, "tp": tp}
        order = self.risk.try_market_order_with_backoff(
            symbol, side, qty, filters=filters, stop_event=self.stop_event
        )
        if order is None:
            self._release_trade()
            return
        if order["status"] != "FILLED":
            raise RuntimeError(f"{symbol}: entry fill unconfirmed")
        filled = float(order["executedQty"])
        price = float(order["avgPrice"])
        if not math.isfinite(filled) or filled <= 0 or not valid_levels(price):
            raise RuntimeError(f"{symbol}: invalid fill or exit levels")
        self.open_trade.update(qty=filled, entry=price)
        self.broker.place_exit_orders(symbol, side, filled, sl, tp)
        if self.portfolio is not None:
            self.portfolio.confirm(symbol, price, sl, filled)
        log.info("%s: protected %s position of %s at %s", symbol, side, filled, price)
