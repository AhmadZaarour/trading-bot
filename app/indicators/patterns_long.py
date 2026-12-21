def is_bullish_engulfing(prev, curr):
    return (
        curr.get("close", 0) > curr.get("open", 0) and
        prev.get("close", 0) < prev.get("open", 0) and
        curr.get("close", 0) > prev.get("open", 0) and
        curr.get("open", 0) < prev.get("close", 0)
    )


def is_hammer(curr):
    open_ = curr.get("open", 0)
    close = curr.get("close", 0)
    low = curr.get("low", 0)
    high = curr.get("high", 0)
    body = abs(close - open_)
    lower_wick = min(open_, close) - low
    upper_wick = high - max(open_, close)

    return (
        lower_wick > 2 * body and
        upper_wick < body
    )


def is_three_white_soldiers(prev2, prev1, curr):
    return (
        prev2["close"] > prev2["open"] and
        prev1["close"] > prev1["open"] and
        curr["close"] > curr["open"] and
        prev1["open"] > prev2["open"] and
        curr["open"] > prev1["open"] and
        prev1["close"] > prev2["close"] and
        curr["close"] > prev1["close"]
    )


def is_bullish_harami(prev, curr):
    return (
        prev["close"] < prev["open"] and  # red
        curr["close"] > curr["open"] and  # green
        curr["open"] > prev["close"] and
        curr["close"] < prev["open"]
    )


def is_tweezer_bottom(prev, curr):
    return (
        abs(prev["low"] - curr["low"]) < 0.2 * (prev["high"] - prev["low"]) and
        prev["close"] < prev["open"] and  # red
        curr["close"] > curr["open"]      # green
    )


def is_bullish_three_inside_up(prev, curr, next_):
    # Harami followed by confirmation
    return (
        prev["close"] < prev["open"] and
        curr["open"] > prev["close"] and
        curr["close"] < prev["open"] and
        next_["close"] > curr["close"] and
        next_["close"] > prev["open"]
    )


def is_rsi_bullish_divergence(df, i, rsi_window=14):
    if i < 2 or i - rsi_window < 0:
        return False

    if "rsi" not in df.columns:
        return False

    prev = df.iloc[i - 1]
    curr = df.iloc[i]

    # Look for lower price low
    if curr.get("low", None) is None or prev.get("low", None) is None:
        return False
    if curr["low"] >= prev["low"]:
        return False

    # Look for higher RSI low
    if curr.get("rsi", None) is None or prev.get("rsi", None) is None:
        return False
    if curr["rsi"] <= prev["rsi"]:
        return False

    return True


def is_fib_bounce(df, i, lookback=7, tolerance=0.001):
    if i < lookback or i >= len(df):
        return False

    recent_low = df["low"].iloc[i - lookback:i].min()
    recent_high = df["high"].iloc[i - lookback:i].max()

    # Ensure it's an uptrend swing (low before high)
    if recent_high <= recent_low:
        return False

    fib_382 = recent_low + (recent_high - recent_low) * 0.382
    fib_618 = recent_low + (recent_high - recent_low) * 0.618

    curr = df.iloc[i]
    prev = df.iloc[i - 1]

    # Check if price recently entered fib zone (wick or close)
    in_zone_prev = fib_382 <= prev["low"] <= fib_618 or fib_382 <= prev["close"] <= fib_618
    # Rejection if now we’re back above fib_618 (close confirmation)
    rejection = curr["close"] > fib_618 * (1 + tolerance)

    return in_zone_prev and rejection


def is_triangle_pattern(df, i, window=8, threshold=0.05):
    if i < window or i > len(df):
        return False

    highs = df["high"].iloc[i - window:i].values
    lows = df["low"].iloc[i - window:i].values

    # Check if highs are approximately equal (flat top)
    highs_flat = all(abs(highs[j] - highs[j + 1]) <= threshold * highs[j] for j in range(len(highs) - 1))

    # Check if lows are ascending (higher lows)
    lows_ascending = all(lows[j] < lows[j + 1] for j in range(len(lows) - 1))

    return highs_flat and lows_ascending


def is_flag_pattern(df, i, window=5):
    if i < window or i > len(df):
        return False

    highs = df["high"].iloc[i - window:i].values
    lows = df["low"].iloc[i - window:i].values

    # Check if highs are ascending and lows are ascending
    highs_ascending = all(highs[j] < highs[j + 1] for j in range(len(highs) - 1))
    lows_ascending = all(lows[j] < lows[j + 1] for j in range(len(lows) - 1))

    return highs_ascending and lows_ascending
