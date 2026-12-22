"""Layer local preferences and temporary overrides over the repository defaults."""

from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

from config.validation import (
    BacktestSettings, RiskSettings, SettingsError, StrategySettings,
    configured_symbols, positive_int,
)
from strategy.profiles import Profile, parse_profiles, registry


CONFIG_DIR = Path(__file__).resolve().parent
INTERVALS = ("1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "6h",
             "8h", "12h", "1d", "3d", "1w", "1M")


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
    custom_profiles: tuple[tuple[str, Profile], ...] = ()

    @classmethod
    def from_dict(cls, values: dict) -> "Settings":
        if not isinstance(values, dict):
            raise SettingsError("Expected a settings mapping")
        data = values.copy()
        try:
            data["custom_profiles"] = parse_profiles(data.get("custom_profiles", {}))
        except ValueError as exc:
            raise SettingsError(str(exc)) from exc
        data["SYMBOL"] = configured_symbols(data.get("SYMBOL"))
        for key, model in (("RISK", RiskSettings), ("strategy", StrategySettings),
                           ("BACKTEST", BacktestSettings)):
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
        for market, profiles in registry(self.custom_profiles).items():
            name = getattr(self.strategy, market)
            if not isinstance(name, str) or name not in profiles:
                raise SettingsError(f"strategy.{market} must be one of {', '.join(profiles)}")
        positive_int("LOOKBACK", self.LOOKBACK)
        positive_int("POLL_SECONDS", self.POLL_SECONDS)
        if self.INTERVAL not in INTERVALS:
            raise SettingsError(f"INTERVAL must be one of {', '.join(INTERVALS)}")

    def to_dict(self) -> dict:
        """Return a detached copy compatible with existing dictionary consumers."""
        data = asdict(self)
        data["custom_profiles"] = {name: profile.to_dict() for name, profile in self.custom_profiles}
        data["SYMBOL"] = self.SYMBOL[0] if len(self.SYMBOL) == 1 else list(self.SYMBOL)
        return data

    def changes_from(self, previous: "Settings") -> dict:
        """Return the individual fields changed since the previous snapshot."""
        before = previous.to_dict()
        diff = {}
        for key, value in self.to_dict().items():
            if isinstance(value, dict):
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
            if key == "custom_profiles" and isinstance(value, dict):
                # Each named record is replaced in full. Null deletes one saved record.
                for name, record in value.items():
                    if record is None:
                        data[key].pop(name, None)
                    else:
                        data[key][name] = record
            elif key in ("RISK", "strategy", "BACKTEST") and isinstance(value, dict):
                data[key].update(value)
            else:
                data[key] = value
        return Settings.from_dict(data)

    def for_testnet(self, market: str) -> dict:
        if market not in ("spot", "futures"):
            raise SettingsError("Expected spot or futures")
        # Both clients request one additional candle that may still be open.
        limit = 1000 if market == "spot" else 1500
        if self.LOOKBACK >= limit:
            raise SettingsError(f"LOOKBACK must be below {limit} for {market} testnet")
        # Simple needs eight candles after EMA-200 warmup for its Fibonacci signal.
        # Adaptive strategies already expand the request to their own minimum.
        if market == "futures" and registry(self.custom_profiles)[market][self.strategy.futures].strategy == "simple" and self.LOOKBACK < 207:
            raise SettingsError("LOOKBACK must be at least 207 for simple futures testnet strategies")
        data = self.to_dict()
        if market == "spot":
            data["SYMBOL"] = self.SYMBOL[0]
        return data

    def for_backtest(self) -> dict:
        if (self.SYMBOL[0], self.INTERVAL) != ("XRPUSDT", "1h"):
            raise SettingsError("Bundled data supports only hourly XRPUSDT as the first SYMBOL")
        # EMA-200 warmup removes 199 bars. A signal also needs a later fill bar.
        if self.BACKTEST.LIMIT is not None and self.BACKTEST.LIMIT < self.LOOKBACK + 201:
            raise SettingsError("BACKTEST.LIMIT must allow LOOKBACK plus at least 201 candles")
        data = self.to_dict()
        data["SYMBOL"] = self.SYMBOL[0]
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
    except (yaml.YAMLError, SettingsError, UnicodeError) as exc:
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
