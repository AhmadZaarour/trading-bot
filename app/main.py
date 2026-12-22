import argparse
import logging
from pathlib import Path
import signal

from backtest.experiments import portfolio_report, save_backtest
from backtest.portfolio import PortfolioBacktester
from backtest.offline import HistoricalData, SimulationBroker
from backtest.runner import Backtester
from backtest.spot_simulation import SpotBacktester
from cli.menu import next_run
from cli.settings_menu import Editor
from config.settings import Settings, SettingsError, SettingsManager, read_yaml
from engine.data import SpotDataProvider
from engine.engine_threader import EngineThreader
from engine.risk import RiskManager
from engine.spot_broker import SpotBroker
from engine.spot_engine import SpotEngine
from strategy.profiles import strategy_factory


def main(settings: Settings | None = None, manager: SettingsManager | None = None):
    manager = manager or SettingsManager()
    editor = Editor(manager, settings or manager.load())
    while True:
        try:
            request = next_run(editor)
        except (EOFError, KeyboardInterrupt):
            print("\nLeaving the menu.")
            return
        if request is None:
            return
        market, backtest, config = request
        if not backtest:
            return run_testnet(market, config)
        try:
            run_backtest(market, config)
        except (OSError, ValueError) as exc:
            print(f"Backtest or export failed. {exc}")


def run_backtest(market, config):
    if isinstance(config["SYMBOL"], list):
        tester = PortfolioBacktester(market, config)
        tester.simulate(start=tester.start, end=tester.end, verbose=False)
        print(portfolio_report(config, market, tester))
        return tester.trades
    strategy = strategy_factory(config, market)()
    broker = SimulationBroker(config)
    data = HistoricalData(market, config["BACKTEST"].get("DATA_SOURCE", "auto"))
    if market == "futures":
        tester = Backtester(RiskManager(broker), broker, strategy, data, config)
    else:
        tester = SpotBacktester(broker, strategy, data, config)
    result = tester.run()
    if config["BACKTEST"].get("SAVE_RESULTS"):
        save_backtest(config, market, tester)
    return result


def run_testnet(market, config):
    factory = strategy_factory(config, market)
    if market == "futures":
        supervisor = EngineThreader(config, factory)

        # Request a cooperative stop even if interrupted during an exchange call.
        def request_stop(signum, frame):
            supervisor.stop()

        previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            supervisor.run()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        return

    broker = SpotBroker(testnet=True)
    spot_engine = SpotEngine(
        SpotDataProvider(testnet=False), broker, factory(),
        symbol=config["SYMBOL"],
        interval=config["INTERVAL"],
        lookback=config["LOOKBACK"],
        risk_per_trade=config["RISK"]["RISK_PER_TRADE"],
        max_bars_per_trade=config["RISK"]["MAX_BARS_PER_TRADE"],
        poll_seconds=config["POLL_SECONDS"],
    )
    spot_engine.run()


def cli(argv=None):
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--overrides", type=Path, help="YAML settings for this run only")
    options.add_argument("--save-settings", type=Path, help="Merge YAML into saved preferences and exit")
    options.add_argument("--reset-settings", action="store_true", help="Remove saved preferences and exit")
    args = parser.parse_args(argv)
    manager = SettingsManager()
    try:
        if args.save_settings:
            manager.save(read_yaml(args.save_settings))
            print(f"Saved preferences to {manager.user_path}")
            return
        if args.reset_settings:
            manager.reset()
            print("Restored default settings.")
            return
        settings = manager.load(args.overrides)
    except (SettingsError, OSError) as exc:
        parser.error(str(exc))

    return main(settings, manager)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cli()
