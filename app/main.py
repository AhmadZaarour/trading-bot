import argparse
import logging
from pathlib import Path
import signal

from backtest.offline import HistoricalData, SimulationBroker
from backtest.runner import Backtester
from backtest.spot_simulation import SpotBacktester
from config.settings import Settings, SettingsError, SettingsManager, read_yaml
from engine.data import SpotDataProvider
from engine.engine_threader import EngineThreader
from engine.risk import RiskManager
from engine.spot_broker import SpotBroker
from engine.spot_engine import SpotEngine
from strategy.profiles import strategy_factory


def main(settings: Settings | None = None):
    if settings is None:
        settings = SettingsManager().load()

    choice = input("1 for futures testnet, 2 for futures backtest, 3 for spot testnet, 4 for spot backtest: ")
    while choice not in ["1", "2", "3", "4"]:
        choice = input("Invalid choice. Please enter 1, 2, 3, or 4: ")

    market = "futures" if choice in ("1", "2") else "spot"
    backtest = choice in ("2", "4")
    config = settings.for_backtest() if backtest else settings.for_testnet(market)
    factory = strategy_factory(config, market)
    if choice == "1":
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

    strategy = factory()
    if backtest:
        broker = SimulationBroker(config)
        if choice == "2":
            tester = Backtester(RiskManager(broker), broker, strategy, HistoricalData("futures"), config)
        else:
            tester = SpotBacktester(broker, strategy, HistoricalData("spot"), config)
        return tester.run()

    broker = SpotBroker(testnet=True)
    spot_engine = SpotEngine(
        SpotDataProvider(testnet=False), broker, strategy,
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

    try:
        return main(settings)
    except SettingsError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cli()
