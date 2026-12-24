"""Independent offline entry rules. A direction at a close can fill at the next open."""

import numpy as np
import pandas as pd


def directions(long, short):
    return pd.Series(np.select([long, short], [1, -1], default=0), index=long.index, dtype="int8")


def trend_following(df):
    """Reclaim the fast EMA after a pullback in an established trend."""
    strong = df.adx >= 22
    above = df.close > df.ema_20
    below = df.close < df.ema_20
    return directions(
        strong & (df.ema_20 > df.ema_50) & (df.ema_50 > df.ema_200) & above & ~above.shift(1, fill_value=True),
        strong & (df.ema_20 < df.ema_50) & (df.ema_50 < df.ema_200) & below & ~below.shift(1, fill_value=True),
    )


def breakout(df):
    """Leave a compact prior trading range on above-average volume."""
    ceiling = df.high.shift().rolling(20).max()
    floor = df.low.shift().rolling(20).min()
    ready = ((ceiling - floor) <= 6 * df.atr.shift()) & (df.volume >= 1.5 * df.volume_sma_20.shift())
    return directions(ready & (df.close > ceiling), ready & (df.close < floor))


def mean_reversion(df):
    """Return inside the bands after an oversold or overbought range excursion."""
    quiet = df.adx < 20
    oversold = (df.close < df.bb_low) & (df.rsi < 30)
    overbought = (df.close > df.bb_high) & (df.rsi > 70)
    inside = (df.close >= df.bb_low) & (df.close <= df.bb_high)
    return directions(quiet & inside & oversold.shift(1, fill_value=False),
                      quiet & inside & overbought.shift(1, fill_value=False))


def momentum(df):
    """Acceleration across two six-bar periods confirmed by an RSI crossing."""
    change = df.close.pct_change(6, fill_method=None)
    previous = change.shift(6)
    return directions(
        (change > .01) & (change > previous) & (df.rsi >= 60) & (df.rsi.shift() < 60),
        (change < -.01) & (change < previous) & (df.rsi <= 40) & (df.rsi.shift() > 40),
    )


def higher_direction(df, step):
    """Map only fully closed four-bar candles back to lower-timeframe closes."""
    groups = df.close.resample(4 * step, origin="epoch", closed="left", label="right")
    close = groups.last().where(groups.count() == 4).dropna()
    fast = close.ewm(span=20, min_periods=20, adjust=False).mean()
    slow = close.ewm(span=50, min_periods=50, adjust=False).mean()
    bias = directions((close > fast) & (fast > slow), (close < fast) & (fast < slow))
    # Lower bars are indexed by open. Their decisions occur one interval later.
    return bias.reindex(df.index + step, method="ffill", fill_value=0).set_axis(df.index)


def multi_timeframe(df, step):
    bias = higher_direction(df, step)
    return directions((bias == 1) & (df.close > df.high.shift().rolling(8).max()),
                      (bias == -1) & (df.close < df.low.shift().rolling(8).min()))


FAMILIES = ("trend_following", "breakout", "mean_reversion", "momentum", "multi_timeframe")


def entry_signals(df, interval):
    return {
        "trend_following": trend_following(df),
        "breakout": breakout(df),
        "mean_reversion": mean_reversion(df),
        "momentum": momentum(df),
        "multi_timeframe": multi_timeframe(df, pd.Timedelta(interval)),
    }
