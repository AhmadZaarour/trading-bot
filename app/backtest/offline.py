"""Local XRPUSDT candles and simulated exchange rules. No exchange clients."""
from decimal import Decimal
from pathlib import Path

import pandas as pd


class HistoricalData:
    def __init__(self, market):
        if market not in ("spot", "futures"):
            raise ValueError("Expected spot or futures")
        self.path = Path(__file__).resolve().parents[1] / "past_data" / f"{market}_3y.csv"

    def latest_df(self, symbol, interval, limit=None):
        if (symbol, interval) != ("XRPUSDT", "1h"):
            raise ValueError("Bundled data supports only hourly XRPUSDT")
        frame = pd.read_csv(self.path, parse_dates=["open_time"], index_col="open_time")
        if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
            raise ValueError("Candle timestamps must be unique and increasing")
        # The collectors fetch through 'now', so the final candle may be incomplete.
        frame = frame.iloc[:-1]
        if limit is not None:
            frame = frame.tail(limit)
        gaps = frame.index.to_series().diff() > pd.Timedelta(hours=1)
        if gaps.any():
            print(f"Warning: {gaps.sum()} time gap(s) in {self.path.name}. "
                  "Only recorded candles count toward holding time.")
        return frame


def floor_step(value, step):
    unit = Decimal(str(step))
    if unit <= 0:
        raise ValueError("Simulation step must be positive")
    return float((Decimal(str(value)) // unit) * unit)


class SimulationBroker:
    """Static sizing assumptions for historical simulations, not current exchange metadata."""

    def __init__(self, config):
        settings = config.get("BACKTEST", {})
        self.filters = {
            "stepSize": float(settings.get("STEP_SIZE", 0.1)),
            "minQty": float(settings.get("MIN_QTY", 0.1)),
            "minNotional": float(settings.get("MIN_NOTIONAL", 5)),
            "tickSize": float(settings.get("TICK_SIZE", 0.0001)),
        }

    def get_filters(self, symbol):
        return self.filters

    round_step = staticmethod(floor_step)
