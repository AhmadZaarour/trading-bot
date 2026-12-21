"""Validation shared by settings and the trading entry points."""

from sys import float_info
from dataclasses import dataclass

from strategy.profiles import DEFAULTS, PROFILES


class SettingsError(ValueError):
    """A configuration error that can be shown before starting any clients."""


def configured_symbols(value) -> tuple[str, ...]:
    """Normalize the legacy single-symbol setting and reject duplicate workers."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value:
        raise SettingsError("SYMBOL must be a symbol or a nonempty list of symbols")
    symbols = []
    for item in value:
        if not isinstance(item, str) or not item.strip().isalnum():
            raise SettingsError("Invalid SYMBOL entry")
        symbol = item.strip().upper()
        if symbol in symbols:
            raise SettingsError(f"Duplicate symbol: {symbol}")
        if not symbol.endswith("USDT") or symbol == "USDT":
            raise SettingsError("SYMBOL must contain USDT pairs")
        symbols.append(symbol)
    return tuple(symbols)


def positive_int(key, value):
    if type(value) is not int or value < 1:
        raise SettingsError(f"{key} must be a positive integer")


def number(key, value):
    if type(value) not in (int, float) or not -float_info.max <= value <= float_info.max:
        raise SettingsError(f"{key} must be a finite number")


@dataclass(frozen=True)
class RiskSettings:
    RISK_PER_TRADE: float
    MAX_POSITIONS: int
    MAX_PORTFOLIO_RISK: float
    MAX_MARGIN_FRACTION: float
    MAX_LEVERAGE: int
    MAX_BARS_PER_TRADE: int

    def __post_init__(self):
        positive_int("RISK.MAX_POSITIONS", self.MAX_POSITIONS)
        positive_int("RISK.MAX_LEVERAGE", self.MAX_LEVERAGE)
        positive_int("RISK.MAX_BARS_PER_TRADE", self.MAX_BARS_PER_TRADE)
        for key in ("RISK_PER_TRADE", "MAX_PORTFOLIO_RISK", "MAX_MARGIN_FRACTION"):
            value = getattr(self, key)
            number(f"RISK.{key}", value)
            if not 0 < value <= 1:
                raise SettingsError(f"RISK.{key} must be greater than 0 and at most 1")
        if self.RISK_PER_TRADE > self.MAX_PORTFOLIO_RISK:
            raise SettingsError("RISK.RISK_PER_TRADE cannot exceed MAX_PORTFOLIO_RISK")


@dataclass(frozen=True)
class StrategySettings:
    futures: str = DEFAULTS["futures"]
    spot: str = DEFAULTS["spot"]

    def __post_init__(self):
        for market, profiles in PROFILES.items():
            name = getattr(self, market)
            if not isinstance(name, str) or name not in profiles:
                raise SettingsError(f"strategy.{market} must be one of {', '.join(profiles)}")


@dataclass(frozen=True)
class BacktestSettings:
    TAKER_FEE: float
    SLIPPAGE_BPS: float
    STEP_SIZE: float
    MIN_QTY: float
    MIN_NOTIONAL: float
    TICK_SIZE: float
    INITIAL_BALANCE: float = 1000
    LIMIT: int | None = None

    def __post_init__(self):
        if self.LIMIT is not None:
            positive_int("BACKTEST.LIMIT", self.LIMIT)
        for key in ("STEP_SIZE", "MIN_QTY", "MIN_NOTIONAL", "TICK_SIZE", "INITIAL_BALANCE"):
            value = getattr(self, key)
            number(f"BACKTEST.{key}", value)
            if value <= 0:
                raise SettingsError(f"BACKTEST.{key} must be positive")
        for key, maximum in (("TAKER_FEE", 1), ("SLIPPAGE_BPS", 10000)):
            value = getattr(self, key)
            number(f"BACKTEST.{key}", value)
            if not 0 <= value < maximum:
                raise SettingsError(f"BACKTEST.{key} must be in [0, {maximum})")
