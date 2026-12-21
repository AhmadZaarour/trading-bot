"""Named, reproducible strategy settings shared by the CLI and offline study."""

from functools import partial

from strategy.adaptive_strategy import AdaptiveFuturesStrategy, AdaptiveSpotStrategy
from strategy.simple_strategy import SimpleStrategy


PROFILES = {
    "futures": {
        "simple": SimpleStrategy,
        "simple_corrected": partial(SimpleStrategy, corrected=True),
        "adaptive_60": partial(AdaptiveFuturesStrategy, score_min=0.60),
        "adaptive_70": partial(AdaptiveFuturesStrategy, score_min=0.70),
        "adaptive_80": partial(AdaptiveFuturesStrategy, score_min=0.80),
    },
    "spot": {
        "volume_12": AdaptiveSpotStrategy,
        "volume_10": partial(AdaptiveSpotStrategy, vol_mult=1.0),
        "volume_15": partial(AdaptiveSpotStrategy, vol_mult=1.5),
        "volume_18": partial(AdaptiveSpotStrategy, vol_mult=1.8),
    },
}
DEFAULTS = {"futures": "simple", "spot": "volume_12"}


def strategy_factory(config, market):
    name = config.get("strategy", {}).get(market, DEFAULTS[market])
    if name not in PROFILES[market]:
        raise ValueError(f"Unknown {market} strategy {name!r}. Choose from {list(PROFILES[market])}")
    return PROFILES[market][name]
