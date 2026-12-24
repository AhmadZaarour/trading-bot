"""Market conditions at a completed signal candle, shared by research and trade logs."""

import numpy as np


REGIMES = ("volatile", "uptrend", "downtrend", "range")
WINDOW = 168
VOLATILITY_MULTIPLE = 1.5
TREND_ADX = 25


def classify(frame, i):
    """Use the signal close and prior candles only, even when given a longer frame."""
    if i < WINDOW:
        return None
    row = frame.iloc[i]
    history = frame.iloc[i - WINDOW:i]
    typical = np.median(history["atr"].to_numpy() / history["close"].to_numpy())
    if row["atr"] / row["close"] >= VOLATILITY_MULTIPLE * typical and typical > 0:
        return "volatile"
    if row["adx"] >= TREND_ADX:
        if row["ema_20"] > row["ema_50"]:
            return "uptrend"
        if row["ema_20"] < row["ema_50"]:
            return "downtrend"
    return "range"
