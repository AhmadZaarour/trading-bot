import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Optional

import pandas as pd
from binance.exceptions import BinanceAPIException
from requests.exceptions import RequestException

from indicators.features import add_indicators


class SpotEngine:
    def __init__(
        self,
        data,
        broker,
        strategy,
        symbol: str,
        interval: str,
        lookback: int,
        risk_per_trade: float,
        max_bars_per_trade: int,
        poll_seconds: int,
    ):
        self.data = data
        self.broker = broker
        self.strategy = strategy
        self.symbol = symbol
        self.interval = interval
        self.lookback = max(lookback, getattr(type(strategy), "min_raw_candles", 0))
        self.risk_per_trade = risk_per_trade
        self.max_bars_per_trade = max_bars_per_trade
        self.poll_seconds = poll_seconds
        self.last_seen_close: Optional[pd.Timestamp] = None
        self.open_trade: Optional[dict] = None

    def run(self) -> None:
        print("Starting spot engine...")
        while True:
            self._poll()
            time.sleep(self.poll_seconds)

    def _poll(self):
        cutoff = time.time_ns() // 1_000_000
        try:
            df = self.data.latest_df(self.symbol, self.interval, self.lookback + 1)
        except (TimeoutError, ConnectionError, RequestException) as exc:
            print(f"{self.symbol}: candle request failed, retrying next poll: {exc}")
            return
        if df.empty:
            return
        closed = df.loc[pd.to_numeric(df["close_time"]) < cutoff].tail(self.lookback)
        if len(closed) < self.lookback:
            return
        latest = closed.index[-1]
        if self.last_seen_close is not None and latest <= self.last_seen_close:
            return
        self.last_seen_close = latest

        position = self.broker.get_position(self.symbol)
        filters = self.broker.get_filters(self.symbol)
        holding = Decimal(str(position["amt"])) >= filters["minQty"]
        if self.open_trade:
            self.open_trade["bars_open"] += 1
            if not holding:
                self.open_trade = None
            elif self.open_trade["bars_open"] >= self.max_bars_per_trade:
                self._force_exit()
            return
        if holding:
            return

        trade = self.strategy.evaluate(add_indicators(closed))
        if trade.get("signal") != "long":
            return
        entry, sl, tp = (Decimal(str(trade[k])) for k in ("entry", "sl", "tp"))
        if not 0 < sl < entry < tp:
            return
        qty, quote = self._size_position(entry, sl)
        if qty <= 0 or quote <= 0 or self.broker.get_open_orders(self.symbol):
            return

        buy = self.broker.market_buy_by_quote(self.symbol, float(quote))
        filled, avg_price = self.broker.parse_filled_buy(buy)
        if filled <= 0:
            return
        base_fee = sum(Decimal(f["commission"]) for f in buy.get("fills", [])
                       if f["commissionAsset"] == filters["baseAsset"])
        sell_qty, _ = self.broker.round_qty_price(self.symbol, Decimal(str(filled)) - base_fee)
        self.open_trade = {
            "symbol": self.symbol, "qty": sell_qty, "entry": avg_price, "bars_open": 0,
            "entry_time": datetime.now(timezone.utc),
        }
        try:
            # The broker derives and rounds the stop-limit price from the stop.
            oco = self.broker.place_sell_oco(
                symbol=self.symbol, qty_base=sell_qty,
                take_profit_price=float(tp), stop_price=float(sl),
            )
            self.open_trade["order_list_id"] = oco["orderListId"]
        except Exception as exc:
            if isinstance(exc, ValueError) or (
                isinstance(exc, BinanceAPIException) and exc.code in (-1013, -2010)
            ):
                # The exchange explicitly rejected protection or local sizing
                # failed before submission. Exit the owned quantity, then halt.
                self._sell_remaining()
                raise RuntimeError(f"{self.symbol}: protective order rejected, check account") from exc
            # A lost response may mean the sell pair is already active.
            # Do not submit another sell against the same balance blindly.
            raise RuntimeError(
                f"{self.symbol}: spot buy filled but protection unconfirmed. "
                "Check the position and open orders manually."
            ) from exc

    def _size_position(self, entry: Decimal, sl: Decimal) -> tuple[Decimal, Decimal]:
        balance = Decimal(str(self.broker.get_usdt_free()))
        sl_dist = abs(entry - sl)
        if sl_dist <= 0:
            return Decimal("0"), Decimal("0")

        risk_amount = balance * Decimal(str(self.risk_per_trade))
        qty = min(risk_amount / sl_dist, balance * Decimal("0.998") / entry)

        qty, _ = self.broker.round_qty_price(self.symbol, qty, None)
        filters = self.broker.get_filters(self.symbol)

        if qty < filters["minQty"]:
            return Decimal("0"), Decimal("0")

        quote = qty * entry
        if filters["minNotional"] is not None and quote < filters["minNotional"]:
            return Decimal("0"), Decimal("0")

        return qty, quote

    def _force_exit(self) -> None:
        # Cancel only our pair, then sell at most the remaining owned quantity.
        self.broker.cancel_oco(self.symbol, order_list_id=self.open_trade["order_list_id"])
        self._sell_remaining()

    def _sell_remaining(self):
        remaining = Decimal(str(self.broker.get_position(self.symbol)["amt"]))
        qty = min(remaining, self.open_trade["qty"])
        minimum = self.broker.get_filters(self.symbol)["minQty"]
        if qty >= minimum:
            self.broker.market_sell(self.symbol, qty)
            if Decimal(str(self.broker.get_position(self.symbol)["amt"])) >= minimum:
                raise RuntimeError(f"{self.symbol}: spot close unconfirmed, check account")
        self.open_trade = None
