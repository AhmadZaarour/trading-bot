"""Convert Binance spot and futures klines to the shared candle format."""

import pandas as pd


COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume",
    "close_time", "qav", "num_trades", "taker_base_vol", "taker_quote_vol", "ignore",
]


def candle_frame(klines) -> pd.DataFrame:
    df = pd.DataFrame(klines, columns=COLUMNS)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(float)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    return df.set_index("open_time")
