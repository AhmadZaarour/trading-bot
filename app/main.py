import logging
from pathlib import Path
import signal

import yaml

from backtest.offline import HistoricalData, SimulationBroker
from backtest.runner import Backtester
from backtest.spot_simulation import SpotBacktester
from engine.broker import BinanceFuturesBroker
from engine.data import BinanceDataProvider, SpotDataProvider
from engine.engine import Engine
from engine.risk import RiskManager
from engine.spot_broker import SpotBroker
from engine.spot_engine import SpotEngine
from strategy.adaptive_strategy import AdaptiveSpotStrategy
from strategy.simple_strategy import SimpleStrategy


def main():
    with Path(__file__).with_name("config").joinpath("default.yaml").open() as file:
        config = yaml.safe_load(file)

    choice = input("1 for futures testnet, 2 for futures backtest, 3 for spot testnet, 4 for spot backtest: ")
    while choice not in ["1", "2", "3", "4"]:
        choice = input("Invalid choice. Please enter 1, 2, 3, or 4: ")

    if isinstance(config["SYMBOL"], list):
        config["SYMBOL"] = config["SYMBOL"][0]
    strategy = SimpleStrategy() if choice in ("1", "2") else AdaptiveSpotStrategy()
    if choice in ("2", "4"):
        broker = SimulationBroker(config)
        if choice == "2":
            tester = Backtester(RiskManager(broker), broker, strategy, HistoricalData("futures"), config)
        else:
            tester = SpotBacktester(broker, strategy, HistoricalData("spot"), config)
        return tester.run()

    settings = dict(
        symbol=config["SYMBOL"],
        interval=config["INTERVAL"],
        lookback=config["LOOKBACK"],
        risk_per_trade=config["RISK"]["RISK_PER_TRADE"],
        max_bars_per_trade=config["RISK"]["MAX_BARS_PER_TRADE"],
    )
    if choice == "3":
        broker = SpotBroker(testnet=True)
        spot_engine = SpotEngine(
            SpotDataProvider(testnet=False), broker, strategy,
            poll_seconds=config["POLL_SECONDS"], **settings,
        )
        spot_engine.run()
    else:
        broker = BinanceFuturesBroker(testnet=True)
        futures_engine = Engine(
            BinanceDataProvider(testnet=True), broker, RiskManager(broker), strategy,
            max_leverage=config["RISK"]["MAX_LEVERAGE"],
            pol_seconds=config["POLL_SECONDS"], **settings,
        )

        # Request a cooperative stop even if interrupted during an exchange call.
        def request_stop(signum, frame):
            futures_engine.stop()

        previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            futures_engine.run()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
