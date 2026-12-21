def is_bearish_engulfing(prev, curr):
    required_keys = ["open", "close"]
    if not all(k in prev for k in required_keys) or not all(k in curr for k in required_keys):
        return False
    return (curr["close"] < curr["open"] and
            prev["close"] > prev["open"] and
            curr["open"] >= prev["close"] and
            curr["close"] <= prev["open"])


def is_hanging_man(curr):
    # Hanging man: small real body near the top, long lower shadow, little or no upper shadow
    body_top = max(curr["open"], curr["close"])
    body_bottom = min(curr["open"], curr["close"])
    lower_shadow = body_bottom - curr["low"]
    upper_shadow = curr["high"] - body_top
    body_size = abs(curr["close"] - curr["open"])
    candle_range = curr["high"] - curr["low"]
    return (
        curr["close"] < curr["open"] and
        lower_shadow > 2 * body_size and
        upper_shadow <= 0.1 * candle_range and
        body_size <= 0.3 * candle_range
    )


def is_bearish_harami(prev, curr):
    # Bearish Harami: previous candle bullish, current candle bearish and contained within previous candle's body
    return (
        prev["close"] > prev["open"] and
        curr["close"] < curr["open"] and
        curr["open"] < prev["close"] and curr["open"] > prev["open"] and
        curr["close"] < prev["close"] and curr["close"] > prev["open"]
    )


def is_three_black_crows(prev2, prev1, curr):
    return (
        prev2["close"] < prev2["open"] and
        prev1["close"] < prev1["open"] and
        curr["close"] < curr["open"] and
        prev1["open"] < prev2["open"] and prev1["open"] > prev2["close"] and
        curr["open"] < prev1["open"] and curr["open"] > prev1["close"] and
        curr["close"] < prev1["close"] and prev1["close"] < prev2["close"]
    )


def is_tweezer_top(prev1, curr):
    required_keys = ["close", "open", "high", "low"]
    if not all(k in curr for k in required_keys) or not all(k in prev1 for k in required_keys):
        return False
    return (curr["close"] < curr["open"] and
            prev1["close"] > prev1["open"] and
            curr["high"] == prev1["high"] and
            curr["low"] > prev1["low"])


def is_bearish_three_inside_down(prev2, prev1, curr):
    # prev2: first candle (bullish), prev1: second candle (bearish, inside prev2), curr: third candle (bearish, closes below prev2 open)
    return (
        prev2["close"] > prev2["open"] and  # first candle bullish
        prev1["close"] < prev1["open"] and  # second candle bearish
        prev1["open"] < prev2["close"] and prev1["close"] > prev2["open"] and  # second candle inside first
        curr["close"] < curr["open"] and  # third candle bearish
        curr["close"] < prev2["open"]  # third closes below first open
    )


def is_fib_bounce_bearish(df, i, lookback=7, tolerance=0.001):
    if i < lookback or i >= len(df):
        return False

    recent_high = df["high"].iloc[i - lookback:i].max()
    recent_low = df["low"].iloc[i - lookback:i].min()

    # Ensure it’s a downtrend swing (high before low)
    if recent_low >= recent_high:
        return False

    fib_382 = recent_high - (recent_high - recent_low) * 0.382
    fib_618 = recent_high - (recent_high - recent_low) * 0.618

    curr = df.iloc[i]
    prev = df.iloc[i - 1]

    # Check if price recently entered fib zone (wick or close)
    in_zone_prev = fib_618 <= prev["high"] <= fib_382 or fib_618 <= prev["close"] <= fib_382
    # Rejection if now we’re back below fib_618 (close confirmation)
    rejection = curr["close"] < fib_618 * (1 - tolerance)

    return in_zone_prev and rejection


def is_bearish_triangle_pattern(df, i, window=8, threshold=0.05):
    if i < window:
        return False
    # For a flat bottom and falling top (descending triangle, bearish)
    highs = df["high"].iloc[i - window:i].values
    lows = df["low"].iloc[i - window:i].values

    # Check if lows are approximately equal (flat bottom)
    lows_flat = all(abs(lows[j] - lows[j + 1]) <= threshold * ((lows[j] + lows[j + 1]) / 2) for j in range(len(lows) - 1))

    # Check if highs are descending (lower highs)
    highs_descending = all(highs[j] > highs[j + 1] for j in range(len(highs) - 1))

    return lows_flat and highs_descending


def is_bearish_flag_pattern(df, i, window=5):
    if i < window:
        return False

    highs = df["high"].iloc[i - window:i].values
    lows = df["low"].iloc[i - window:i].values

    # Check if highs are descending and lows are flat or slightly ascending (bearish flag)
    highs_descending = all(highs[j] > highs[j + 1] for j in range(len(highs) - 1))
    lows_flat_or_ascending = all(lows[j] <= lows[j + 1] * 1.02 for j in range(len(lows) - 1))  # allow up to 2% rise

    return highs_descending and lows_flat_or_ascending
