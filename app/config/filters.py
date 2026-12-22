"""Offline portfolio order filters, keyed by market and symbol."""

from dataclasses import dataclass

from config.validation import SettingsError, configured_symbols, number


@dataclass(frozen=True)
class OrderFilters:
    STEP_SIZE: float
    MIN_QTY: float
    MIN_NOTIONAL: float
    TICK_SIZE: float

    def __post_init__(self):
        for field, value in vars(self).items():
            number(field, value)
            if value <= 0:
                raise SettingsError(f"{field} must be positive")


def merge_filters(base, changes):
    if not isinstance(changes, dict) or changes.keys() - {"spot", "futures"}:
        raise SettingsError("portfolio_filters must be a mapping by market (spot or futures)")
    result = {market: records.copy() for market, records in base.items()}
    for market, entries in changes.items():
        if not isinstance(entries, dict):
            raise SettingsError(f"portfolio_filters.{market} must be a mapping by symbol")
        records = result.setdefault(market, {})
        if not entries:
            continue
        symbols = configured_symbols(list(entries))
        for symbol, fields in zip(symbols, entries.values(), strict=True):
            if not isinstance(fields, dict):
                raise SettingsError(f"Expected filter fields for {market} {symbol}")
            records[symbol] = records.get(symbol, {}) | fields
    return result


def parse_filters(entries):
    records = []
    for market, symbols in merge_filters({}, entries).items():
        for symbol, fields in symbols.items():
            try:
                records.append((market, symbol, OrderFilters(**fields)))
            except (TypeError, ValueError) as exc:
                raise SettingsError(f"Invalid filters for {market} {symbol}. {exc}") from exc
    return tuple(records)
