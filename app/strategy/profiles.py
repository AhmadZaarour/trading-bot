"""Named strategy factories shared by the CLI, workers and offline study."""

from dataclasses import dataclass
from inspect import signature
import re
from sys import float_info

from strategy.adaptive_strategy import AdaptiveFuturesStrategy, AdaptiveSpotStrategy
from strategy.simple_strategy import SimpleStrategy


# Only these implementations can be constructed from configuration.
STRATEGIES = {
    "simple": ("futures", SimpleStrategy),
    "adaptive_futures": ("futures", AdaptiveFuturesStrategy),
    "adaptive_spot": ("spot", AdaptiveSpotStrategy),
}
DEFAULTS = {"futures": "simple", "spot": "volume_12"}


@dataclass(frozen=True)
class Profile:
    strategy: str
    parameters: tuple[tuple[str, float | bool], ...]

    @property
    def market(self):
        return STRATEGIES[self.strategy][0]

    @property
    def min_raw_candles(self):
        return getattr(STRATEGIES[self.strategy][1], "min_raw_candles", 0)

    def __call__(self):
        return STRATEGIES[self.strategy][1](**dict(self.parameters))

    def to_dict(self):
        return {"strategy": self.strategy, "parameters": dict(self.parameters)}


def make_profile(strategy, parameters) -> Profile:
    if not isinstance(strategy, str) or strategy not in STRATEGIES:
        raise ValueError(f"Expected a strategy from {', '.join(STRATEGIES)}")
    defaults = {key: arg.default for key, arg in signature(STRATEGIES[strategy][1]).parameters.items()}
    if not isinstance(parameters, dict) or parameters.keys() - defaults.keys():
        raise ValueError(f"Allowed parameters for {strategy} are {', '.join(defaults)}")
    values = defaults | parameters
    for key, value in values.items():
        if isinstance(defaults[key], bool):
            if type(value) is not bool:
                raise ValueError(f"{key} must be true or false")
        elif type(value) not in (int, float) or not -float_info.max <= value <= float_info.max:
            raise ValueError(f"{key} must be a finite number")
        elif key == "score_min" and not 0 <= value <= 0.95:
            # The six weighted terms in score_setup sum to 0.95.
            raise ValueError("score_min must be between 0 and 0.95")
        elif key == "adx_min" and not 0 <= value <= 100:
            raise ValueError("adx_min must be between 0 and 100")
        elif key in ("min_rr", "vol_mult") and value <= 0:
            raise ValueError(f"{key} must be positive")
    return Profile(strategy, tuple(values.items()))


PROFILES = {
    "futures": {
        "simple": make_profile("simple", {}),
        "simple_corrected": make_profile("simple", {"corrected": True}),
        "adaptive_60": make_profile("adaptive_futures", {"score_min": 0.60}),
        "adaptive_70": make_profile("adaptive_futures", {"score_min": 0.70}),
        "adaptive_80": make_profile("adaptive_futures", {"score_min": 0.80}),
    },
    "spot": {
        "volume_12": make_profile("adaptive_spot", {"vol_mult": 1.2}),
        "volume_10": make_profile("adaptive_spot", {"vol_mult": 1.0}),
        "volume_15": make_profile("adaptive_spot", {"vol_mult": 1.5}),
        "volume_18": make_profile("adaptive_spot", {"vol_mult": 1.8}),
    },
}


def parse_profiles(entries) -> tuple[tuple[str, Profile], ...]:
    if not isinstance(entries, dict):
        raise ValueError("custom_profiles must be a mapping")
    result = []
    for name, spec in entries.items():
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", name):
            raise ValueError("Use 1–40 lowercase letters, digits or underscores, starting with a letter")
        if any(name in profiles for profiles in PROFILES.values()):
            raise ValueError(f"Built-in profile {name} is reserved")
        if not isinstance(spec, dict) or set(spec) != {"strategy", "parameters"}:
            raise ValueError(f"Profile {name} requires strategy and parameters")
        try:
            profile = make_profile(spec["strategy"], spec["parameters"])
        except ValueError as exc:
            raise ValueError(f"Profile {name}: {exc}") from exc
        result.append((name, profile))
    return tuple(result)


def registry(custom_profiles):
    """Build a private catalog so loading one session never changes another."""
    catalog = {market: profiles.copy() for market, profiles in PROFILES.items()}
    for name, profile in custom_profiles:
        catalog[profile.market][name] = profile
    return catalog


def strategy_factory(config, market, name=None):
    if name is None:
        name = config.get("strategy", {}).get(market, DEFAULTS[market])
    profiles = registry(parse_profiles(config.get("custom_profiles", {})))[market]
    if name not in profiles:
        raise ValueError(f"Unknown {market} strategy {name!r}. Choose from {list(profiles)}")
    return profiles[name]
