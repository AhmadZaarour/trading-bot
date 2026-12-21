from indicators.features import dynamic_tp_sl, get_bearish_indicators, get_bullish_indicators
from indicators.patterns_long import is_fib_bounce
from indicators.patterns_short import is_fib_bounce_bearish
from .base import Strategy


class SimpleStrategy(Strategy):
    def __init__(self, *, corrected=False):
        self.corrected = corrected

    def evaluate(self, df):
        return self.test_evaluate(df, len(df) - 1)

    def test_evaluate(self, df, i):
        if i < 2:
            return {"signal": None}
        curr = df.iloc[i]
        entry = float(curr["close"])
        rsi = curr["rsi"]
        # These are necessary conditions. Skip pattern detection when neither
        # direction can enter, especially during a multi-year parameter sweep.
        long = entry > curr["ema_20"] and 50 < rsi < 70 and is_fib_bounce(df, i)
        short = entry < curr["ema_20"] and 30 < rsi < 50 and is_fib_bounce_bearish(df, i)
        if not (long or short):
            return {"signal": None}

        older, recent = df.iloc[i - 2], df.iloc[i - 1]
        if not self.corrected:
            # Preserve the original profile for comparisons and existing users.
            older, recent = recent, older
        args = (df, i, older, recent, curr, curr["volume_sma_20"])
        bullish, _, support = get_bullish_indicators(*args)
        bearish, _, resistance = get_bearish_indicators(*args)
        if not self.corrected:
            resistance, support = support, resistance
        tp_long, sl_long, tp_short, sl_short = dynamic_tp_sl(
            entry, resistance, support, float(curr["atr"])
        )
        if long and bullish:
            return {"signal": "long", "tp": tp_long, "sl": sl_long, "entry": entry}
        if short and bearish:
            return {"signal": "short", "tp": tp_short, "sl": sl_short, "entry": entry}
        return {"signal": None}
