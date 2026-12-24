"""Edit validated snapshots without writing temporary run overrides to disk."""

from cli.prompts import choose, confirm, percent, percentage_points
from cli.strategy_menu import describe, strategy_menu
from cli.worker_menu import show_workers, worker_menu
from config.settings import INTERVALS, Settings, SettingsError, SettingsManager


def optional_date(text):
    return None if text.lower() == "all" else text


def yes_no(text):
    if text.lower() not in ("yes", "no", "y", "n"):
        raise ValueError("Enter y or n")
    return text.lower() in ("y", "yes")


def limit(text):
    return None if text.lower() == "all" else int(text)


# Labels carry the input units. YAML stores percentages as fractions.
RISK = (
    ("RISK_PER_TRADE", "Risk per trade (%)", percent),
    ("MAX_PORTFOLIO_RISK", "Maximum portfolio risk (%)", percent),
    ("MAX_POSITIONS", "Maximum positions", int),
    ("MAX_LEVERAGE", "Maximum leverage (x)", int),
    ("MAX_MARGIN_FRACTION", "Maximum margin usage (%)", percent),
    ("MAX_BARS_PER_TRADE", "Maximum bars per trade", int),
)
ENGINE = (
    ("LOOKBACK", "Lookback (candles)", int),
    ("POLL_SECONDS", "Polling interval (seconds)", int),
)
PAPER = (("INITIAL_BALANCE", "Virtual starting balance (USDT)", float),)
BACKTEST = (
    ("INITIAL_BALANCE", "Starting balance (USDT)", float),
    ("LIMIT", "Recent candles (count or all)", limit),
    ("TAKER_FEE", "Taker fee per fill (%)", percent),
    ("SLIPPAGE_BPS", "Slippage per fill (bps)", float),
    ("STEP_SIZE", "Quantity step", float),
    ("MIN_QTY", "Minimum quantity", float),
    ("MIN_NOTIONAL", "Minimum order (USDT)", float),
    ("TICK_SIZE", "Price tick", float),
    ("START", "Start UTC (YYYY-MM-DD or all)", optional_date),
    ("END", "End excluded (YYYY-MM-DD or all)", optional_date),
    ("VALIDATION_START", "Validation from (YYYY-MM-DD)", str),
    ("HOLDOUT_START", "Holdout from (YYYY-MM-DD)", str),
    ("COMPARISON_MARKET", "Compare (both/futures/spot)", str.lower),
    ("SAVE_RESULTS", "Save experiments (y/n)", yes_no),
    ("DATA_SOURCE", "Source (auto/managed/bundled)", str.lower),
)


def field_labels(values, fields):
    labels = []
    for key, label, parse in fields:
        value = getattr(values, key)
        if parse is percent:
            value = percentage_points(value)
        labels.append(f"{label:<32} {value if value is not None else 'all'}")
    return labels


def show_changes(settings, changes):
    print("\nMenu edits to save")
    if "SYMBOL" in changes:
        print("  Symbols", ", ".join(settings.SYMBOL))
    if "INTERVAL" in changes:
        print("  Interval", settings.INTERVAL)
    for market, name in changes.get("strategy", {}).items():
        print(f"  {market.title()} strategy  {name}")
    for name, record in changes.get("custom_profiles", {}).items():
        detail = describe(dict(settings.custom_profiles)[name]) if record else "remove"
        print(f"  {name}  {detail}")
    for symbol, spec in changes.get("futures_workers", {}).items():
        print(f"  {symbol} futures worker")
        if spec is None:
            print("    Clear overrides")
        else:
            for key, value in spec.items():
                if key == "risk_per_trade" and value is not None:
                    value = f"{percentage_points(value)}%"
                print(f"    {key}  {value if value is not None else 'inherit'}")
    for section, fields in (("RISK", RISK), ("BACKTEST", BACKTEST), ("PAPER", PAPER), (None, ENGINE)):
        values = getattr(settings, section) if section else settings
        keys = changes.get(section, {}) if section else changes
        for label in field_labels(values, [field for field in fields if field[0] in keys]):
            print(" ", label)


def show_settings(settings):
    print("\n=== Current configuration ===")
    print("Symbols  ", ", ".join(settings.SYMBOL))
    print("Interval ", settings.INTERVAL)
    print("Futures  ", settings.strategy.futures)
    print("Spot     ", settings.strategy.spot)
    for name, profile in settings.custom_profiles:
        print(f"  {name}  {describe(profile)}")
    show_workers(settings)
    for title, values, fields in (("Risk", settings.RISK, RISK), ("Engine", settings, ENGINE),
                                  ("Backtest", settings.BACKTEST, BACKTEST), ("Paper", settings.PAPER, PAPER)):
        print(f"\n{title}")
        for label in field_labels(values, fields):
            print(" ", label)


class Editor:
    def __init__(self, manager: SettingsManager, settings: Settings):
        self.manager = manager
        self.baseline = self.current = settings

    @property
    def dirty(self):
        return self.current != self.baseline

    def change(self, changes):
        try:
            self.current = self.current.with_overrides(changes)
        except SettingsError as exc:
            print(f"Unchanged. {exc}")

    def edit_fields(self, title, section, fields):
        while True:
            values = getattr(self.current, section) if section else self.current
            choice = choose(title, field_labels(values, fields))
            if not choice:
                return
            key, label, parse = fields[choice - 1]
            raw = input(f"{label} (Enter to cancel) > ").strip()
            if not raw:
                continue
            try:
                change = {key: parse(raw)}
            except (ValueError, ArithmeticError):
                print("Unchanged. Enter y or n." if parse is yes_no else "Unchanged. Enter a valid number in the displayed units.")
                continue
            self.change({section: change} if section else change)

    def save(self):
        changes = self.current.changes_from(self.baseline)
        if not changes:
            print("No menu edits to save.")
            return
        show_changes(self.current, changes)
        if confirm("Save these edits for future runs?"):
            self.manager.save(changes)
            self.baseline = self.current
            print("Saved menu edits. Other session overrides stay temporary.")

    def edit(self):
        while True:
            title = "Settings" + (" (unsaved edits)" if self.dirty else "")
            choice = choose(title, [
                f"Market interval   {self.current.INTERVAL}",
                f"Symbols           {', '.join(self.current.SYMBOL)}",
                "Risk management", "Engine settings", "Backtest settings",
                "Strategy defaults", "Save menu edits", "Reset to factory defaults",
                "Discard unsaved edits", "Futures testnet workers", "Paper trading",
            ])
            if choice == 0:
                return
            if choice == 1:
                print("Available intervals", ", ".join(INTERVALS))
                value = input("Interval (Enter to cancel) > ").strip()
                if value:
                    self.change({"INTERVAL": value})
            elif choice == 2:
                print("Futures testnet, portfolio runs and menu 12 use all pairs. Single-pair runs use the first.")
                value = input("USDT pairs separated by commas (Enter to cancel) > ").strip()
                if value:
                    self.change({"SYMBOL": value.split(",")})
            elif choice == 3:
                self.edit_fields("Risk management", "RISK", RISK)
            elif choice == 4:
                self.edit_fields("Engine settings", None, ENGINE)
            elif choice == 5:
                self.edit_fields("Backtest settings", "BACKTEST", BACKTEST)
            elif choice == 6:
                strategy_menu(self)
            elif choice == 7:
                try:
                    self.save()
                except (SettingsError, OSError) as exc:
                    print(f"Save failed. {exc}")
            elif choice == 8 and confirm("Remove saved preferences and clear all session changes?"):
                try:
                    self.baseline = self.current = self.manager.reset()
                    print("Restored factory defaults.")
                except (SettingsError, OSError) as exc:
                    print(f"Reset failed. {exc}")
            elif choice == 9 and self.dirty and confirm("Discard all unsaved menu edits?"):
                self.current = self.baseline
            elif choice == 10:
                worker_menu(self)
            elif choice == 11:
                self.edit_fields("Paper trading", "PAPER", PAPER)
