"""Local historical candles and simulated exchange rules. No exchange clients."""

import pandas as pd

from engine.precision import floor_step
from past_data.store import Dataset


def history_path(config, market):
    return Dataset(market, config["SYMBOL"], config["INTERVAL"]).source(
        config["BACKTEST"].get("DATA_SOURCE", "auto"))


class HistoricalData:
    def __init__(self, market, source="auto"):
        if market not in ("spot", "futures"):
            raise ValueError("Expected spot or futures")
        self.market = market
        self.source = source

    def latest_df(self, symbol, interval, limit=None):
        dataset = Dataset(self.market, symbol, interval)
        path = dataset.source(self.source)
        if path.suffix == ".parquet":
            frame = dataset.read()
        else:
            frame = pd.read_csv(path, parse_dates=["open_time"], index_col="open_time")
            # Legacy downloads included a possibly unfinished candle.
            frame = dataset.validate(frame.iloc[:-1], legacy=True)
        if limit is not None:
            frame = frame.tail(limit)
        gaps = dataset.gaps(frame)
        if gaps:
            print(f"Warning: {gaps} missing candle(s) in {path.name}. "
                  "Only recorded candles count toward holding time.")
        return frame


class SimulationBroker:
    """Static sizing assumptions for historical simulations, not current exchange metadata."""

    def __init__(self, config, market=None):
        self.filters = self._filters(config.get("BACKTEST", {}))
        self.pairs = {symbol: self._filters(values)
                      for symbol, values in config.get("portfolio_filters", {}).get(market, {}).items()}

    @staticmethod
    def _filters(settings):
        return {
            "stepSize": float(settings.get("STEP_SIZE", 0.1)),
            "minQty": float(settings.get("MIN_QTY", 0.1)),
            "minNotional": float(settings.get("MIN_NOTIONAL", 5)),
            "tickSize": float(settings.get("TICK_SIZE", 0.0001)),
        }

    def get_filters(self, symbol):
        return self.pairs[symbol] if self.pairs else self.filters

    round_step = staticmethod(floor_step)
