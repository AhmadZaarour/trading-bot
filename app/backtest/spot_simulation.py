from engine.precision import floor_step
from backtest.runner import Backtester


class SpotBacktester(Backtester):
    market = "Spot"
    sides = ("long",)

    def __init__(self, broker, strategy, data, config, initial_balance=None):
        super().__init__(None, broker, strategy, data, config, initial_balance)

    def _size_position(self, entry, sl, filters, symbol, equity):
        risk_qty = equity * self.risk_per_trade / (entry - sl)
        # Spot has no borrowed capital. Reserve the entry fee before rounding.
        affordable = self.balance / (entry * (1 + self.taker_fee))
        qty = floor_step(min(risk_qty, affordable), filters["stepSize"])
        return qty if qty >= filters["minQty"] else 0.0
