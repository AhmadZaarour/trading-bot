"""Interactive run selection. Exchange clients are created only after confirmation."""

from pathlib import Path

from binance.exceptions import BinanceAPIException, BinanceRequestException
from requests.exceptions import RequestException

from backtest.experiments import saved_reports
from backtest.offline import history_path
from backtest.optimize import periods, run_comparison
from backtest.regimes import run_research
from backtest.study import FAMILIES, POLICIES, run_study
from cli.paper_menu import paper_menu
from cli.prompts import choose, confirm, percentage_points
from cli.settings_menu import Editor, show_settings
from cli.strategy_menu import describe, strategy_menu
from cli.worker_menu import show_workers
from config.settings import SettingsError
from past_data.download import fetch_history
from past_data.manage import datasets, date_window, manage
from strategy.profiles import strategy_factory


def select_market(title):
    selection = choose(title, ["Futures", "Spot"])
    return (None, "futures", "spot")[selection]


def show_portfolio(settings, config, market):
    print(f"Interval       {settings.INTERVAL}   Lookback {settings.LOOKBACK} candles")
    print("Fill priority in order, with simulated filters")
    workers = settings.worker_plan() if market == "futures" else {}
    for symbol in settings.SYMBOL:
        worker = workers.get(symbol)
        profile = worker.profile if worker else settings.strategy.spot
        risk = worker.risk_per_trade if worker else settings.RISK.RISK_PER_TRADE
        f = config["portfolio_filters"][market][symbol]
        print(f"  {symbol}  {profile}  Risk {percentage_points(risk)}%  Step {f['STEP_SIZE']}  "
              f"Minimum {f['MIN_QTY']}  Notional {f['MIN_NOTIONAL']}  Tick {f['TICK_SIZE']}")
    if market == "spot":
        print("Cash-funded long positions only.")


def review_run(editor, market, backtest, *, portfolio=False):
    while True:
        settings = editor.current
        try:
            if portfolio:
                config = settings.for_portfolio(market)
            else:
                config = settings.for_backtest(market) if backtest else settings.for_testnet(market)
        except SettingsError as exc:
            print(f"Cannot start. {exc}")
            if not choose("Run settings", ["Edit settings"], "Cancel"):
                return
            editor.edit()
            continue

        risk = settings.RISK
        symbols = config["SYMBOL"]
        mode = "Offline backtest" if backtest else "Binance TESTNET"
        if portfolio:
            mode = "Offline portfolio backtest"
        print(f"\n=== {mode} · {market.title()} ===")
        if portfolio:
            show_portfolio(settings, config, market)
        elif market == "futures" and not backtest:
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
        if market == "futures" or portfolio:
            positions = 1 if backtest and not portfolio else min(len(settings.SYMBOL), risk.MAX_POSITIONS)
            print(f"Portfolio risk {percentage_points(risk.MAX_PORTFOLIO_RISK)}%   Position limit {positions}")
        if backtest:
            simulation = settings.BACKTEST
            print("History       ", config["BACKTEST"]["DATA_SOURCE"] if portfolio else history_path(config, market))
            show_window(simulation, None if portfolio else symbols)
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


def show_window(simulation, symbol):
    print(f"UTC window     {simulation.START or 'first bar'} to {simulation.END or 'end of data'} (end date excluded)")
    if symbol is not None:
        print(f"Order filters  Step {simulation.STEP_SIZE}   Minimum {simulation.MIN_QTY}   "
              f"Notional {simulation.MIN_NOTIONAL}   Tick {simulation.TICK_SIZE}")
    if symbol and symbol != "XRPUSDT":
        print("Check these simulated order filters for this pair. The defaults assume XRPUSDT.")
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
        print(f"History        {config['SYMBOL']} {config['INTERVAL']} · {config['BACKTEST']['DATA_SOURCE']}")
        simulation = settings.BACKTEST
        show_window(simulation, config["SYMBOL"])
        print(f"Validation     {simulation.VALIDATION_START}   Holdout {simulation.HOLDOUT_START}")
        markets = "futures and spot" if simulation.COMPARISON_MARKET == "both" else simulation.COMPARISON_MARKET
        prompt = (f"Study offline strategy selection by regime for {markets}?"
                  if research else f"Compare all {markets} profiles on local history?")
        if confirm(prompt):
            print("Running offline comparison...")
            print(run_research(config) if research else run_comparison(config))
    except (ValueError, OSError) as exc:
        print(f"Comparison failed. {exc}")


def strategy_study(settings):
    try:
        config = settings.for_strategy_study()
        periods(config)
        simulation = settings.BACKTEST
        print(f"Independent {simulation.COMPARISON_MARKET} accounts · {settings.INTERVAL} · "
              f"{', '.join(settings.SYMBOL)} · {config['BACKTEST']['DATA_SOURCE']}")
        print(f"Validation     {simulation.VALIDATION_START}   Holdout {simulation.HOLDOUT_START}")
        print(f"Balance        {simulation.INITIAL_BALANCE:,.2f} USDT per pair")
        show_window(simulation, None)
        family = choose("Entry family", ["All", *FAMILIES])
        if not family:
            return
        policy = choose("Exit policy", ["All", *POLICIES])
        if not policy:
            return
        families = FAMILIES if family == 1 else (FAMILIES[family - 2],)
        policies = POLICIES if policy == 1 else (POLICIES[policy - 2],)
        if confirm("Run the offline study with these fixed rules?"):
            print(run_study(config, families=families, policies=policies))
    except (ValueError, OSError) as exc:
        print(f"Study failed. {exc}")


def manage_history(settings):
    action = choose("Manage historical data", ["Update from Binance public archives", "Check local files"])
    if not action:
        return
    choice = choose("Markets", ["Futures", "Spot", "Both"])
    if not choice:
        return
    market = ("futures", "spot", "both")[choice - 1]
    symbols = input(f"Pairs separated by commas (Enter for {', '.join(settings.SYMBOL)}) > ").strip()
    intervals = input(f"Intervals separated by commas (Enter for {settings.INTERVAL}) > ").strip()
    start = input("Start UTC YYYY-MM-DD (Enter for three years before end) > ").strip()
    end = input("Exclusive end UTC YYYY-MM-DD (Enter for today) > ").strip()
    try:
        items = datasets(market, symbols.split(",") if symbols else list(settings.SYMBOL),
                         [i.strip() for i in intervals.split(",")] if intervals else [settings.INTERVAL])
        start, end = date_window(start, end)
    except ValueError as exc:
        print(f"Invalid history selection. {exc}")
        return
    if action == 1 and not confirm(f"Update {len(items)} local files from {start.date()} to before {end.date()}?"):
        return
    if not manage(items, start, end, check=action == 2):
        print("Some datasets are missing candles or failed validation.")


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
            "Select or edit strategy profiles", "Settings", "Export historical CSV",
            "View current configuration", "View saved experiments",
            "Research strategy selection by regime (offline)", "Manage historical data",
            "Run offline portfolio backtest", "Study entry and exit strategies (offline)",
            "Paper trading and journal",
        ], "Exit")
        if choice == 0:
            if not editor.dirty or confirm("Exit and discard unsaved menu edits?"):
                return
        elif choice in (1, 2, 11):
            backtest = choice != 1
            market = select_market("Offline backtest" if backtest else "Binance testnet")
            if market:
                config = review_run(editor, market, backtest, portfolio=choice == 11)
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
        elif choice == 10:
            manage_history(editor.current)
        elif choice == 12:
            strategy_study(editor.current)
        elif choice == 13:
            paper_menu(editor.current)
