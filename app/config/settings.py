"""Layer local preferences and temporary overrides over the repository defaults."""

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from config.filters import OrderFilters, merge_filters, parse_filters
from config.validation import (
    BacktestSettings, PaperSettings, RiskSettings, SettingsError, StrategySettings,
    configured_symbols, positive_int,
)
from config.workers import INTERVALS, FuturesWorker, WorkerOverride, merge_workers, resolve_workers, worker_changes
from past_data.store import Dataset
from strategy.profiles import Profile, parse_profiles, registry


CONFIG_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot. Field names match the existing YAML and engine keys."""

    SYMBOL: tuple[str, ...]
    INTERVAL: str
    LOOKBACK: int
    POLL_SECONDS: int
    RISK: RiskSettings
    strategy: StrategySettings
    BACKTEST: BacktestSettings
    PAPER: PaperSettings = PaperSettings()
    custom_profiles: tuple[tuple[str, Profile], ...] = ()
    portfolio_filters: tuple[tuple[str, str, OrderFilters], ...] = ()
    futures_workers: tuple[tuple[str, WorkerOverride], ...] = ()

    @classmethod
    def from_dict(cls, values: dict) -> "Settings":
        if not isinstance(values, dict):
            raise SettingsError("Expected a settings mapping")
        data = values.copy()
        try:
            data["custom_profiles"] = parse_profiles(data.get("custom_profiles", {}))
        except ValueError as exc:
            raise SettingsError(str(exc)) from exc
        data["portfolio_filters"] = parse_filters(data.get("portfolio_filters", {}))
        assignments = merge_workers({}, data.get("futures_workers", {}))
        data["futures_workers"] = tuple((symbol, WorkerOverride(**values)) for symbol, values in assignments.items())
        data["SYMBOL"] = configured_symbols(data.get("SYMBOL"))
        for key, model in (("RISK", RiskSettings), ("strategy", StrategySettings),
                           ("BACKTEST", BacktestSettings), ("PAPER", PaperSettings)):
            section = data.get(key, {})
            if not isinstance(section, dict):
                raise SettingsError(f"{key} must be a mapping")
            try:
                data[key] = model(**section)
            except TypeError as exc:
                raise SettingsError(f"Invalid {key} settings: {exc}") from exc
        try:
            return cls(**data)
        except TypeError as exc:
            raise SettingsError(f"Invalid settings: {exc}") from exc

    def __post_init__(self):
        catalog = registry(self.custom_profiles)
        for market, profiles in catalog.items():
            name = getattr(self.strategy, market)
            if not isinstance(name, str) or name not in profiles:
                raise SettingsError(f"strategy.{market} must be one of {', '.join(profiles)}")
        positive_int("LOOKBACK", self.LOOKBACK)
        positive_int("POLL_SECONDS", self.POLL_SECONDS)
        if self.INTERVAL not in INTERVALS:
            raise SettingsError(f"INTERVAL must be one of {', '.join(INTERVALS)}")

        resolve_workers(self, catalog["futures"])

    def worker_plan(self) -> dict[str, FuturesWorker]:
        return resolve_workers(self, registry(self.custom_profiles)["futures"])

    def validated_worker_plan(self) -> dict[str, FuturesWorker]:
        plan = self.worker_plan()
        for symbol, worker in plan.items():
            # Reserve one candle for the open bar. Simple needs eight after EMA-200 warmup.
            if worker.lookback >= 1500:
                raise SettingsError(f"{symbol} needs LOOKBACK below 1500 for futures testnet")
            if worker.factory.strategy == "simple" and worker.lookback < 207:
                raise SettingsError(f"{symbol} needs LOOKBACK of at least 207 for simple futures strategies")
        return plan

    def to_dict(self) -> dict:
        """Return a detached copy compatible with existing dictionary consumers."""
        data = asdict(self)
        data["portfolio_filters"] = {}
        for market, symbol, filters in self.portfolio_filters:
            data["portfolio_filters"].setdefault(market, {})[symbol] = asdict(filters)
        data["futures_workers"] = {symbol: worker.to_dict() for symbol, worker in self.futures_workers}
        data["custom_profiles"] = {name: profile.to_dict() for name, profile in self.custom_profiles}
        data["SYMBOL"] = self.SYMBOL[0] if len(self.SYMBOL) == 1 else list(self.SYMBOL)
        return data

    def changes_from(self, previous: "Settings") -> dict:
        """Return the individual fields changed since the previous snapshot."""
        before = previous.to_dict()
        diff = {}
        for key, value in self.to_dict().items():
            if key == "futures_workers":
                value = worker_changes(before[key], value)
                if not value:
                    continue
            elif key == "portfolio_filters":
                changes = {market: worker_changes(before[key].get(market, {}), rows)
                           for market, rows in value.items()}
                value = {market: rows for market, rows in changes.items() if rows}
                if not value:
                    continue
            elif isinstance(value, dict):
                removed = {k: None for k in before[key] if k not in value}
                value = removed | {k: v for k, v in value.items() if v != before[key].get(k)}
                if not value:
                    continue
            elif value == before[key]:
                continue
            diff[key] = value
        return diff

    def with_overrides(self, changes: dict) -> "Settings":
        """Merge section keys, replacing lists such as SYMBOL in full."""
        if not isinstance(changes, dict):
            raise SettingsError("Settings overrides must be a mapping")
        data = self.to_dict()
        for key, value in changes.items():
            if key == "futures_workers":
                data[key] = merge_workers(data[key], value)
            elif key == "portfolio_filters":
                data[key] = merge_filters(data[key], value)
            elif key == "custom_profiles" and isinstance(value, dict):
                # Each named record is replaced in full. Null deletes one saved record.
                for name, record in value.items():
                    if record is None:
                        data[key].pop(name, None)
                    else:
                        data[key][name] = record
            elif key in ("RISK", "strategy", "BACKTEST", "PAPER") and isinstance(value, dict):
                data[key].update(value)
            else:
                data[key] = value
        return Settings.from_dict(data)

    def for_testnet(self, market: str) -> dict:
        if market not in ("spot", "futures"):
            raise SettingsError("Expected spot or futures")
        data = self.to_dict()
        data.pop("portfolio_filters")
        if market == "spot":
            if self.LOOKBACK >= 1000:
                raise SettingsError("LOOKBACK must be below 1000 for spot testnet")
            data["SYMBOL"] = self.SYMBOL[0]
            data.pop("futures_workers")
        else:
            self.validated_worker_plan()
        return data

    def for_portfolio(self, market: str) -> dict:
        if market not in ("spot", "futures"):
            raise SettingsError("Expected spot or futures")
        if len(self.SYMBOL) < 2:
            raise SettingsError("Choose at least two pairs under Settings > Symbols.")
        if market == "futures" and any(w.interval != self.INTERVAL for w in self.worker_plan().values()):
            raise SettingsError("Portfolio runs require every futures worker to use the global interval.")
        data = self._offline_config((market,), self.SYMBOL)
        filters = data["portfolio_filters"].get(market, {})
        for symbol in self.SYMBOL:
            if symbol not in filters:
                raise SettingsError(f"Configure portfolio_filters.{market}.{symbol} before simulating this pair")
        data["portfolio_filters"] = {market: {symbol: filters[symbol] for symbol in self.SYMBOL}}
        if market == "spot":
            data.pop("futures_workers")
        return data

    def for_strategy_study(self) -> dict:
        selection = self.BACKTEST.COMPARISON_MARKET
        markets = ("futures", "spot") if selection == "both" else (selection,)
        data = self._offline_config(markets, self.SYMBOL)
        data["SYMBOL"] = list(self.SYMBOL)
        data.pop("futures_workers")
        for market in markets:
            for symbol in self.SYMBOL:
                if symbol not in data["portfolio_filters"].get(market, {}):
                    raise SettingsError(f"Configure portfolio_filters.{market}.{symbol} for this study")
        return data

    def for_backtest(self, market=None) -> dict:
        selection = market or self.BACKTEST.COMPARISON_MARKET
        markets = ("spot", "futures") if selection == "both" else (selection,)
        data = self._offline_config(markets, self.SYMBOL[:1])
        data["SYMBOL"] = self.SYMBOL[0]
        data.pop("futures_workers")
        data.pop("portfolio_filters")
        return data

    def _offline_config(self, markets, symbols):
        try:
            paths = [Dataset(m, symbol, self.INTERVAL).source(self.BACKTEST.DATA_SOURCE)
                     for m in markets for symbol in symbols]
        except ValueError as exc:
            raise SettingsError(str(exc)) from exc
        if len({path.suffix for path in paths}) != 1:
            raise SettingsError("Mixed managed and bundled history. Sync all selected datasets or select one data source.")
        # EMA-200 warmup removes 199 bars. A signal also needs a later fill bar.
        if self.BACKTEST.LIMIT is not None and self.BACKTEST.LIMIT < self.LOOKBACK + 201:
            raise SettingsError("BACKTEST.LIMIT must allow LOOKBACK plus at least 201 candles")
        data = self.to_dict()
        # Pin the source across subprocesses and save the resolved choice in experiment settings.
        data["BACKTEST"]["DATA_SOURCE"] = "managed" if paths[0].suffix == ".parquet" else "bundled"
        return data


class _SettingsLoader(yaml.SafeLoader):
    """Reject duplicate keys instead of silently overwriting a risk limit."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise SettingsError(f"Duplicate YAML key in mapping at line {node.start_mark.line + 1}")
        return mapping


def read_yaml(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as file:
            data = yaml.load(file, Loader=_SettingsLoader)
    except OSError as exc:
        raise SettingsError(f"Cannot read {path}: {exc.strerror}") from exc
    except (yaml.YAMLError, ValueError) as exc:
        raise SettingsError(f"Invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SettingsError(f"{path} must contain a settings mapping")
    return data


class SettingsManager:
    def __init__(self, directory: Path = CONFIG_DIR):
        self.defaults_path = directory / "default.yaml"
        self.user_path = directory / "user.yaml"

    def defaults(self) -> Settings:
        return Settings.from_dict(read_yaml(self.defaults_path))

    def _saved(self, defaults: Settings) -> Settings:
        if not self.user_path.exists():
            return defaults
        return defaults.with_overrides(read_yaml(self.user_path))

    def load(self, overrides: dict | Path | None = None) -> Settings:
        settings = self._saved(self.defaults())
        if isinstance(overrides, Path):
            overrides = read_yaml(overrides)
        return settings if overrides is None else settings.with_overrides(overrides)

    def save(self, changes: dict) -> Settings:
        """Persist only differences from defaults. Never inherit session overrides."""
        factory = self.defaults()
        settings = self._saved(factory).with_overrides(changes)
        diff = settings.changes_from(factory)

        file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.user_path.parent,
                                  prefix=".user.yaml.", delete=False)
        temp = Path(file.name)
        try:
            with file:
                yaml.safe_dump(diff, file, sort_keys=False)
            temp.replace(self.user_path)
        finally:
            temp.unlink(missing_ok=True)
        return settings

    def reset(self) -> Settings:
        """Recover even when the saved preferences cannot be parsed."""
        defaults = self.defaults()
        self.user_path.unlink(missing_ok=True)
        return defaults
