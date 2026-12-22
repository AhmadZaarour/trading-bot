from typing import List, Tuple

import numpy as np
import pandas as pd
import ta

from .patterns_short import (
    is_bearish_engulfing,
    is_bearish_flag_pattern,
    is_bearish_harami,
    is_bearish_three_inside_down,
    is_bearish_triangle_pattern,
    is_fib_bounce_bearish,
    is_hanging_man,
    is_three_black_crows,
    is_tweezer_top,
)
from .patterns_long import (
    is_bullish_engulfing,
    is_bullish_harami,
    is_bullish_three_inside_up,
    is_fib_bounce,
    is_flag_pattern,
    is_hammer,
    is_rsi_bullish_divergence,
    is_three_white_soldiers,
    is_triangle_pattern,
    is_tweezer_bottom,
)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) < 28:  # ADX needs two full 14-bar windows.
        return df.iloc[:0].copy()
    df = df.copy()
    # EMA
    df["ema_20"] = ta.trend.EMAIndicator(df["close"], window=20).ema_indicator()
    df["ema_50"] = ta.trend.EMAIndicator(df["close"], window=50).ema_indicator()
    df["ema_200"] = ta.trend.EMAIndicator(df["close"], window=200).ema_indicator()
    # RSI
    df["rsi"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi()
    # MACD
    macd = ta.trend.MACD(df["close"])
    df["macd_line"] = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_hist"] = macd.macd_diff()
    # ATR
    atr = ta.volatility.AverageTrueRange(
        high=df["high"], low=df["low"], close=df["close"], window=14
    )
    df["atr"] = atr.average_true_range()
    # ADX
    adx = ta.trend.ADXIndicator(
        high=df["high"], low=df["low"], close=df["close"], window=14
    )
    df["adx"] = adx.adx()
    # Bollinger Bands
    bb = ta.volatility.BollingerBands(df["close"], window=20, window_dev=2)
    df["bb_high"] = bb.bollinger_hband()
    df["bb_mid"] = bb.bollinger_mavg()
    df["bb_low"] = bb.bollinger_lband()
    df["bb_width"] = (df["bb_high"] - df["bb_low"]) / df["bb_mid"]
    # Volume
    df["volume_sma_20"] = df["volume"].rolling(20).mean()

    return df.dropna()


def dynamic_tp_sl(
    entry: float,
    r_levels: List[float],
    s_levels: List[float],
    atr: float,
    atr_mult_sl: float = 1.0,
    atr_mult_tp: float = 2.0,
    tolerance_atr_mult: float = 2.0,
    tp_buffer: float = 0.002,  # 0.2%
    sl_buffer: float = 0.002,  # 0.2%
) -> Tuple[float, float, float, float]:
    if atr <= 0:
        atr = entry * 0.002

    sl_long = entry - atr_mult_sl * atr
    tp_long = entry + atr_mult_tp * atr
    sl_short = entry + atr_mult_sl * atr
    tp_short = entry - atr_mult_tp * atr

    nearest_res_above = min((r for r in (r_levels or []) if r > entry), default=None)
    nearest_sup_below = max((s for s in (s_levels or []) if s < entry), default=None)

    # Apply the same nearby support and resistance to both directions.
    if nearest_sup_below is not None and (entry - nearest_sup_below) <= tolerance_atr_mult * atr:
        sl_long = nearest_sup_below * (1.0 - sl_buffer)
        tp_short = nearest_sup_below * (1.0 + tp_buffer)
    if nearest_res_above is not None and (nearest_res_above - entry) <= tolerance_atr_mult * atr:
        tp_long = nearest_res_above * (1.0 - tp_buffer)
        sl_short = nearest_res_above * (1.0 + sl_buffer)

    # sanity
    if tp_long <= entry:
        tp_long = entry + atr_mult_tp * atr
    if sl_long >= entry:
        sl_long = entry - atr_mult_sl * atr

    if tp_short >= entry:
        tp_short = entry - atr_mult_tp * atr
    if sl_short <= entry:
        sl_short = entry + atr_mult_sl * atr

    return float(tp_long), float(sl_long), float(tp_short), float(sl_short)


def get_bearish_indicators(df, i, prev2, prev1, curr):
    r_levels = get_resistance_levels(df, i, curr)

    # Candle patterns
    has_bearish_pattern = any([
        is_bearish_engulfing(prev1, curr),
        is_hanging_man(curr),
        is_three_black_crows(prev2, prev1, curr),
        is_bearish_harami(prev1, curr),
        is_tweezer_top(prev1, curr),
        is_bearish_three_inside_down(prev2, prev1, curr)
    ])

    # Indicators
    indicators = {
        "fib_bounce": is_fib_bounce_bearish(df, i),
        "triangle_confluence": is_bearish_triangle_pattern(df, i),
        "flag_pattern": is_bearish_flag_pattern(df, i),
    }

    return has_bearish_pattern, indicators, r_levels


def get_bullish_indicators(df, i, prev2, prev1, curr):
    s_levels = get_support_levels(df, i, curr)

    # Candle patterns
    has_bullish_pattern = any([
        is_bullish_engulfing(prev1, curr),
        is_hammer(curr),
        is_three_white_soldiers(prev2, prev1, curr),
        is_bullish_harami(prev1, curr),
        is_tweezer_bottom(prev1, curr),
        is_bullish_three_inside_up(prev2, prev1, curr)
    ])

    indicators = {
        "rsi_divergence": is_rsi_bullish_divergence(df, i),
        "fib_bounce": is_fib_bounce(df, i),
        "triangle_confluence": is_triangle_pattern(df, i),
        "flag_pattern": is_flag_pattern(df, i),
    }

    return has_bullish_pattern, indicators, s_levels


def rr_for(direction, entry, tp, sl):
    if direction == "long" and sl is not None and tp is not None and sl < entry < tp:
        return (tp - entry) / (entry - sl)
    if direction == "short" and sl is not None and tp is not None and tp < entry < sl:
        return (entry - tp) / (sl - entry)
    return 0.0


def _cluster_levels(values: np.ndarray, tol_pct: float, min_touches: int) -> List[Tuple[float, int]]:
    """
    Sort + cluster consecutive values that are within tol_pct of the running cluster mean.
    Returns [(cluster_mean, touches), ...] sorted by cluster_mean.
    """
    if len(values) == 0:
        return []

    vals = np.sort(values.astype(float))
    clusters: List[Tuple[float, int]] = []

    cur_sum = float(vals[0])
    cur_count = 1
    cur_mean = cur_sum

    for v in vals[1:]:
        # Compare to current cluster mean (more stable than comparing to v itself)
        if abs(v - cur_mean) / max(cur_mean, 1e-12) <= tol_pct:
            cur_sum += float(v)
            cur_count += 1
            cur_mean = cur_sum / cur_count
        else:
            if cur_count >= min_touches:
                clusters.append((cur_mean, cur_count))
            cur_sum = float(v)
            cur_count = 1
            cur_mean = cur_sum

    if cur_count >= min_touches:
        clusters.append((cur_mean, cur_count))

    return clusters


def get_support_levels(
    df: pd.DataFrame,
    i: int,
    curr,
    lookback: int = 15,
    min_touches: int = 3,
    top_n: int = 1,
) -> List[float]:
    if i < lookback:
        return []

    lows = df["low"].iloc[i - lookback : i].to_numpy()
    ref_price = float(df["close"].iloc[i - 1])
    atr_pct = curr["atr"] / curr["close"]  # e.g. 0.008 = 0.8%
    tolerance = min(0.015, max(0.004, 2.0 * atr_pct))

    clusters = _cluster_levels(lows, tolerance, min_touches)
    # supports = clusters below price, pick closest below (highest level)
    supports = [(lvl, touches) for (lvl, touches) in clusters if lvl < ref_price]
    supports.sort(key=lambda x: x[0], reverse=True)  # closest below first

    return [lvl for (lvl, _) in supports[:top_n]]


def get_resistance_levels(
    df: pd.DataFrame,
    i: int,
    curr,
    lookback: int = 15,
    min_touches: int = 3,
    top_n: int = 1,
) -> List[float]:
    if i < lookback:
        return []

    highs = df["high"].iloc[i - lookback : i].to_numpy()
    ref_price = float(df["close"].iloc[i - 1])
    atr_pct = curr["atr"] / curr["close"]  # e.g. 0.008 = 0.8%
    tolerance = min(0.015, max(0.004, 2.0 * atr_pct))

    clusters = _cluster_levels(highs, tolerance, min_touches)
    # resistances = clusters above price, pick closest above (lowest level)
    resistances = [(lvl, touches) for (lvl, touches) in clusters if lvl > ref_price]
    resistances.sort(key=lambda x: x[0])  # closest above first

    return [lvl for (lvl, _) in resistances[:top_n]]
