"""Per-symbol overrides and the resolved settings used by futures testnet workers."""

from dataclasses import asdict, dataclass, fields

from config.validation import SettingsError, configured_symbols, number
from strategy.profiles import Profile


INTERVALS = ("1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h",
             "8h", "12h", "1d", "3d", "1w", "1M")


@dataclass(frozen=True)
class WorkerOverride:
    profile: str | None = None
    interval: str | None = None
    risk_per_trade: float | None = None

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class FuturesWorker:
    profile: str
    factory: Profile
    interval: str
    risk_per_trade: float
    lookback: int


def merge_workers(base: dict, changes: dict) -> dict:
    """Merge individual fields so changing a profile preserves the symbol's risk."""
    if not isinstance(changes, dict):
        raise SettingsError("futures_workers must be a mapping")
    if not changes:
        return base.copy()
    symbols = configured_symbols(list(changes))
    allowed = {field.name for field in fields(WorkerOverride)}
    result = base.copy()
    for symbol, patch in zip(symbols, changes.values(), strict=True):
        if patch is None:
            result.pop(symbol, None)
            continue
        if not isinstance(patch, dict) or patch.keys() - allowed:
            raise SettingsError(f"{symbol} accepts only profile, interval and risk_per_trade")
        merged = {k: v for k, v in (result.get(symbol, {}) | patch).items() if v is not None}
        if merged:
            result[symbol] = merged
        else:
            result.pop(symbol, None)
    return result


def worker_changes(before, after):
    """Keep unrelated session overrides out of a saved menu edit."""
    changes = {symbol: None for symbol in before if symbol not in after}
    for symbol, record in after.items():
        old = before.get(symbol, {})
        if record != old:
            changes[symbol] = {key: record.get(key) for key in sorted(old.keys() | record.keys())
                               if old.get(key) != record.get(key)}
    return changes


def resolve_workers(settings, profiles: dict[str, Profile]) -> dict[str, FuturesWorker]:
    overrides = dict(settings.futures_workers)
    for symbol in overrides.keys() - set(settings.SYMBOL):
        raise SettingsError(f"Add {symbol} to SYMBOL or clear its futures worker settings first")
    plan = {}
    for symbol in settings.SYMBOL:
        assignment = overrides.get(symbol, WorkerOverride())
        name = assignment.profile if assignment.profile is not None else settings.strategy.futures
        if not isinstance(name, str) or name not in profiles:
            raise SettingsError(f"{symbol} requires a valid futures profile")
        interval = assignment.interval if assignment.interval is not None else settings.INTERVAL
        if interval not in INTERVALS:
            raise SettingsError(f"Invalid futures interval for {symbol}")
        cap = settings.RISK.RISK_PER_TRADE
        risk = assignment.risk_per_trade if assignment.risk_per_trade is not None else cap
        number(f"{symbol}.risk_per_trade", risk)
        if not 0 < risk <= cap:
            raise SettingsError(f"{symbol} risk must be positive and at most RISK_PER_TRADE ({cap:.2%})")
        factory = profiles[name]
        plan[symbol] = FuturesWorker(name, factory, interval, risk, max(settings.LOOKBACK, factory.min_raw_candles))
    return plan
