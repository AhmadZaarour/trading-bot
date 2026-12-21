import os
from decimal import Decimal
from typing import Any, Dict
from uuid import uuid4

from binance.client import Client
from binance.exceptions import BinanceAPIException
from dotenv import load_dotenv
from requests.exceptions import RequestException

from .broker_base import Broker
from .precision import floor_step


def _decimal(value):
    """Binance expects decimal strings, including for very small ticks."""
    return format(Decimal(str(value)), "f")


class BinanceFuturesBroker(Broker):
    """USD-M futures adapter for one-way position mode."""

    def __init__(self, testnet: bool = True):
        load_dotenv()
        # Only cancel exits created by this broker instance.
        self._exit_prefix = f"tb-{uuid4().hex[:12]}-"
        suffix = "_TEST" if testnet else ""
        self.client = Client(
            os.getenv("API_KEY" + suffix), os.getenv("API_SECRET" + suffix), testnet=testnet
        )

    def get_filters(self, symbol: str) -> Dict[str, Any]:
        for item in self.client.futures_exchange_info()["symbols"]:
            if item["symbol"] == symbol:
                filters = {f["filterType"]: f for f in item["filters"]}
                lot = filters["LOT_SIZE"]
                market = filters.get("MARKET_LOT_SIZE", lot)
                return {
                    "stepSize": float(lot["stepSize"]),
                    "marketStepSize": float(market["stepSize"]) or float(lot["stepSize"]),
                    "tickSize": float(filters["PRICE_FILTER"]["tickSize"]),
                    "minQty": max(float(lot["minQty"]), float(market["minQty"])),
                    "minNotional": float(filters.get("MIN_NOTIONAL", {}).get("notional", 0)),
                }
        raise ValueError(f"Symbol {symbol} not found")

    def set_leverage(self, symbol: str, leverage: int) -> None:
        self.client.futures_change_leverage(symbol=symbol, leverage=leverage)

    def get_funds(self) -> tuple[float, float]:
        balances = self.client.futures_account_balance()
        usdt = next(b for b in balances if b["asset"] == "USDT")
        equity = float(usdt["balance"]) + min(0.0, float(usdt.get("crossUnPnl", 0)))
        return equity, float(usdt["availableBalance"])

    def get_balance(self) -> float:
        return self.get_funds()[1]

    def get_position(self, symbol: str) -> Dict[str, Any]:
        positions = self.client.futures_position_information(symbol=symbol)
        if positions == []:
            return {"amt": 0.0, "entryPrice": 0.0}
        if len(positions) != 1 or positions[0]["positionSide"] != "BOTH":
            raise RuntimeError(f"{symbol} requires one-way position mode")
        p = positions[0]
        return {"amt": float(p["positionAmt"]), "entryPrice": float(p["entryPrice"])}

    def check_entry(self, symbol: str) -> None:
        if self.client.futures_get_position_mode()["dualSidePosition"]:
            raise RuntimeError("Hedge mode is unsupported")
        if (
            self.get_position(symbol)["amt"]
            or self.client.futures_get_open_orders(symbol=symbol)
            or self.client.futures_get_open_algo_orders(symbol=symbol)
        ):
            raise RuntimeError(f"{symbol} already has a position or open orders")

    def market_order(self, symbol: str, side: str, qty: float) -> Dict[str, Any]:
        client_id = "tb-" + uuid4().hex
        try:
            return self.client.futures_create_order(
                symbol=symbol, side=side, type="MARKET", quantity=_decimal(qty),
                newOrderRespType="RESULT", newClientOrderId=client_id,
            )
        except BinanceAPIException as exc:
            if exc.code not in (-1006, -1007) and exc.status_code < 500:
                raise
        except (ConnectionError, TimeoutError, RequestException):
            pass

        # A timed-out POST might already have filled. Never send a second entry.
        try:
            result = self.client.futures_get_order(symbol=symbol, origClientOrderId=client_id)
            if result["status"] == "FILLED":
                return result
        except Exception as exc:
            raise RuntimeError(f"{symbol}: verify unresolved entry {client_id} manually") from exc
        raise RuntimeError(f"{symbol}: verify unresolved entry {client_id} manually")

    def place_exit_orders(self, symbol: str, side: str, qty: float, sl: float, tp: float) -> None:
        for kind, price in (("STOP_MARKET", sl), ("TAKE_PROFIT_MARKET", tp)):
            result = self.client.futures_create_algo_order(
                symbol=symbol, side="SELL" if side == "BUY" else "BUY",
                algoType="CONDITIONAL", type=kind, triggerPrice=_decimal(price),
                quantity=_decimal(qty), reduceOnly="true",
                clientAlgoId=self._exit_prefix + uuid4().hex[:18],
            )
            if result["algoStatus"] != "NEW":
                raise RuntimeError(f"{symbol} {kind} was not accepted")

    def _exits(self, symbol):
        return [o for o in self.client.futures_get_open_algo_orders(symbol=symbol)
                if o["clientAlgoId"].startswith(self._exit_prefix)]

    def exits_active(self, symbol: str) -> bool:
        return {o["orderType"] for o in self._exits(symbol) if o["algoStatus"] == "NEW"} == {
            "STOP_MARKET", "TAKE_PROFIT_MARKET"
        }

    def close_all_positions(self, symbol: str) -> None:
        """Leave protective orders in place until the exchange confirms zero exposure."""
        amount = self.get_position(symbol)["amt"]
        if amount:
            self.client.futures_create_order(
                symbol=symbol, side="SELL" if amount > 0 else "BUY", type="MARKET",
                quantity=_decimal(abs(amount)), reduceOnly="true", newOrderRespType="RESULT",
            )
            if self.get_position(symbol)["amt"]:
                raise RuntimeError(f"{symbol} still has an open position")

        exits = self._exits(symbol)
        for order in exits:
            self.client.futures_cancel_algo_order(symbol=symbol, algoId=order["algoId"])
        if exits and self._exits(symbol):
            raise RuntimeError(f"{symbol} still has protective orders")

    def round_step(self, qty, step):
        return floor_step(qty, step)

    def round_tick(self, price, tick):
        return floor_step(price, tick)
