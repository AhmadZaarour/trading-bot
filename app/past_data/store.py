"""Validated local historical candles. This module never connects to Binance."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from config.validation import configured_symbols


ROOT = Path(__file__).resolve().parents[2] / "data"
INTERVALS = ("1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h", "8h", "12h", "1d")
PRICES = ["open", "high", "low", "close"]
COLUMNS = [*PRICES, "volume", "close_time"]


def utc_today():
    return pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()


@dataclass(frozen=True)
class Dataset:
    market: str
    symbol: str
    interval: str

    def __post_init__(self):
        if self.market not in ("futures", "spot"):
            raise ValueError("Expected futures or spot")
        object.__setattr__(self, "symbol", configured_symbols([self.symbol])[0])
        if self.interval not in INTERVALS:
            raise ValueError(f"Historical intervals are {', '.join(INTERVALS)}")

    @property
    def path(self):
        return ROOT / self.market / self.symbol / f"{self.interval}.parquet"

    @property
    def step(self):
        return pd.Timedelta(self.interval)

    @property
    def identity(self):
        return {"market": self.market, "symbol": self.symbol, "interval": self.interval}

    def source(self, preference="auto"):
        if preference not in ("auto", "managed", "bundled"):
            raise ValueError("Expected data source auto, managed or bundled")
        if preference != "bundled" and self.path.is_file():
            return self.path
        if preference != "managed" and (self.symbol, self.interval) == ("XRPUSDT", "1h"):
            return Path(__file__).with_name(f"{self.market}_3y.csv")
        raise ValueError(f"No {preference} history for {self.market} {self.symbol} {self.interval}. "
                         "Update local history in menu 10. Bundled data covers only hourly XRPUSDT.")

    def validate(self, frame, *, legacy=False, live_at=None):
        index = frame.index
        if frame.empty or not isinstance(index, pd.DatetimeIndex) or index.hasnans or index.tz is not None:
            raise ValueError("Expected nonempty UTC candles indexed by open_time")
        if not index.is_unique or not index.is_monotonic_increasing:
            raise ValueError("Duplicate or unordered candle timestamps")
        if not index.floor(self.step).equals(index):
            raise ValueError(f"Misaligned {self.interval} open time")
        if not set(COLUMNS).issubset(frame):
            raise ValueError("Incomplete candle columns")
        if not all(pd.api.types.is_numeric_dtype(frame[key]) for key in COLUMNS):
            raise ValueError("Expected numeric candle values")
        expected_close = (index + self.step).as_unit("ms").asi8 - 1
        bad = index[frame["close_time"].to_numpy() != expected_close]
        if len(bad):
            if (legacy and self.market == "spot" and list(bad) == [pd.Timestamp("2023-03-24 12:00")]
                    and frame.loc[bad[0], "close_time"] == 1679661588301):
                print("Warning: bundled spot history retains one short candle at 2023-03-24 12:00 UTC.")
            else:
                raise ValueError(f"Invalid close time for {self.interval} candle at {bad[0]}")
        if live_at is not None:
            if index[-1] != live_at.floor(self.step):
                raise ValueError("Public feed has no current candle. Check the feed and UTC clock.")
        elif index[-1] + self.step > utc_today():
            raise ValueError("Archive contains an incomplete UTC day")
        if not np.isfinite(frame[COLUMNS].to_numpy(dtype=float)).all():
            raise ValueError("Non-finite candle values")
        if ((frame[PRICES] <= 0).any().any() or (frame.volume < 0).any()
                or (frame.high < frame[PRICES].max(axis=1)).any()
                or (frame.low > frame[PRICES].min(axis=1)).any()):
            raise ValueError("Invalid OHLC prices or volume")
        return frame

    def gaps(self, frame):
        distance = frame.index.to_series().diff()
        return int((distance[distance > self.step] // self.step - 1).sum())

    def read(self):
        frame = pd.read_parquet(self.path, engine="pyarrow")
        for key, value in self.identity.items():
            if key not in frame or frame[key].isna().any() or not frame[key].eq(value).all():
                raise ValueError(f"{self.path.name} has the wrong {key}")
        return self.validate(frame.drop(columns=list(self.identity)))

    def write(self, frame):
        self.validate(frame)
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=self.path.parent, suffix=".tmp", delete=False) as handle:
            temp = Path(handle.name)
        try:
            frame[COLUMNS].assign(**self.identity).to_parquet(temp, engine="pyarrow", compression="zstd")
            temp.replace(self.path)
        finally:
            temp.unlink(missing_ok=True)
