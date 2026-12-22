"""Interactive run selection. Exchange clients are created only after confirmation."""

from pathlib import Path

from binance.exceptions import BinanceAPIException, BinanceRequestException
from requests.exceptions import RequestException

from backtest.experiments import saved_reports
from backtest.optimize import periods, run_comparison
from backtest.regimes import run_research
from cli.prompts import choose, confirm, percentage_points
from cli.settings_menu import Editor, show_settings
from cli.strategy_menu import describe, strategy_menu
from cli.worker_menu import show_workers
from config.settings import SettingsError
from past_data.download import fetch_history
from strategy.profiles import strategy_factory


def select_market(title):
    selection = choose(title, ["Futures", "Spot"])
    return (None, "futures", "spot")[selection]


def review_run(editor, market, backtest):
    while True:
        settings = editor.current
        try:
            config = settings.for_backtest() if backtest else settings.for_testnet(market)
        except SettingsError as exc:
            print(f"Cannot start. {exc}")
            if not choose("Run settings", ["Edit settings"], "Cancel"):
                return
            editor.edit()
            continue

        risk = settings.RISK
        symbols = config["SYMBOL"]
        mode = "Offline backtest" if backtest else "Binance TESTNET"
        print(f"\n=== {mode} · {market.title()} ===")
        if market == "futures" and not backtest:
            show_workers(settings)
        else:
            print("Symbol        ", symbols)
            print("Strategy      ", config["strategy"][market])
            factory = strategy_factory(config, market)
            print("Parameters    ", describe(factory))
            lookback = settings.LOOKBACK if backtest else max(settings.LOOKBACK, factory.min_raw_candles)
            print(f"Interval       {settings.INTERVAL}   Lookback {lookback} candles")
            print(f"Trade risk     {percentage_points(risk.RISK_PER_TRADE)}%")
        print(f"Holding limit  {risk.MAX_BARS_PER_TRADE} bars")
        if market == "futures":
            print(f"Leverage cap   {risk.MAX_LEVERAGE}x   Margin cap {percentage_points(risk.MAX_MARGIN_FRACTION)}%")
            positions = 1 if backtest else min(len(settings.SYMBOL), risk.MAX_POSITIONS)
            print(f"Portfolio risk {percentage_points(risk.MAX_PORTFOLIO_RISK)}%   Position limit {positions}")
        if backtest:
            simulation = settings.BACKTEST
            show_window(simulation)
            print(f"Balance        {simulation.INITIAL_BALANCE:,.2f} USDT   Candles {simulation.LIMIT or 'all'}")
            print(f"Costs per fill {percentage_points(simulation.TAKER_FEE)}% fee   {simulation.SLIPPAGE_BPS} bps slippage")
        else:
            print(f"Polling        Every {settings.POLL_SECONDS} seconds")
            print("This run can place orders on Binance testnet.")
            if editor.dirty:
                print("Unsaved edits will apply to this run and expire when trading stops.")
        action = choose("Review run", ["Start", "Edit settings"], "Cancel")
        if action == 1:
            return config
        if action == 0:
            return
        editor.edit()


def show_window(simulation):
    print(f"UTC window     {simulation.START or 'first bar'} to {simulation.END or 'end of data'} (end date excluded)")
    print("Save results  ", "yes" if simulation.SAVE_RESULTS else "no")


def history():
    reports = saved_reports()
    if not reports:
        print("No saved experiments. Enable saving under Settings > Backtest settings.")
        return
    index = choose("Saved experiments · UTC", [p.parent.name for p in reports])
    if index:
        path = reports[index - 1]
        try:
            print(path.read_text(encoding="utf-8"))
            print(f"Experiment files in {path.parent}")
        except (OSError, UnicodeError) as exc:
            print(f"Could not read report. {exc}")


def compare_profiles(settings, *, research=False):
    try:
        config = settings.for_backtest()
        periods(config)
        simulation = settings.BACKTEST
        show_window(simulation)
        print(f"Validation     {simulation.VALIDATION_START}   Holdout {simulation.HOLDOUT_START}")
        markets = "futures and spot" if simulation.COMPARISON_MARKET == "both" else simulation.COMPARISON_MARKET
        prompt = (f"Study offline strategy selection by regime for {markets}?"
                  if research else f"Compare all {markets} profiles on the bundled data?")
        if confirm(prompt):
            print("Running offline comparison...")
            print(run_research(config) if research else run_comparison(config))
    except (ValueError, OSError) as exc:
        print(f"Comparison failed. {exc}")


def download_history(settings):
    market = select_market("Download historical data")
    if not market:
        return
    symbol = settings.SYMBOL[0]
    interval = settings.INTERVAL
    filename = f"{symbol}_{market}_{interval}_3y.csv"
    raw = input(f"New CSV filename (Enter for {filename}) > ").strip()
    try:
        path = Path(raw or filename).expanduser()
    except RuntimeError as exc:
        print(f"Invalid path. {exc}")
        return
    if path.suffix.lower() != ".csv" or path.exists():
        print("Choose a new .csv file. Existing files are preserved.")
        return
    if not confirm(f"Download three years of {symbol} {market} {interval} candles to {path}?"):
        return
    try:
        frame = fetch_history(market, symbol, interval)
        if frame.empty:
            print("No candles returned. No file written.")
            return
        frame.to_csv(path, index_label="open_time", mode="x")
        print(f"Saved {len(frame)} rows to {path}")
    except (OSError, ValueError, RequestException, BinanceAPIException, BinanceRequestException) as exc:
        print(f"Download failed. {exc}")


def next_run(editor: Editor):
    """Handle menu actions until the user confirms a run or exits."""
    while True:
        title = "Trading bot" + (" · unsaved edits" if editor.dirty else "")
        choice = choose(title, [
            "Start testnet trading", "Run offline backtest", "Compare strategies",
            "Select or edit strategy profiles", "Settings", "Download historical data",
            "View current configuration", "View saved experiments",
            "Research strategy selection by regime (offline)",
        ], "Exit")
        if choice == 0:
            if not editor.dirty or confirm("Exit and discard unsaved menu edits?"):
                return
        elif choice in (1, 2):
            backtest = choice == 2
            market = select_market("Offline backtest" if backtest else "Binance testnet")
            if market:
                config = review_run(editor, market, backtest)
                if config is not None:
                    return market, backtest, config
        elif choice == 3:
            compare_profiles(editor.current)
        elif choice == 4:
            strategy_menu(editor)
        elif choice == 5:
            editor.edit()
        elif choice == 6:
            download_history(editor.current)
        elif choice == 7:
            show_settings(editor.current)
        elif choice == 8:
            history()
        elif choice == 9:
            compare_profiles(editor.current, research=True)
