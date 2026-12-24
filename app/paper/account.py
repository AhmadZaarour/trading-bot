"""Pin an account's simulated execution rules and historical reference."""

import pandas as pd

from backtest.analytics import summarize
from backtest.exits import POLICIES
from backtest.offline import HistoricalData, SimulationBroker
from backtest.runner import Backtester
from backtest.spot_simulation import SpotBacktester
from engine.risk import RiskManager
from indicators.features import add_indicators
from past_data.store import Dataset
from strategy.families import FAMILIES, entry_signals
from strategy.profiles import make_profile, strategy_factory


def plan(settings, market, symbol=None, family=None, policy=None, balance=None):
    symbol = (symbol or settings.SYMBOL[0]).upper()
    if market not in ("spot", "futures") or symbol not in settings.SYMBOL:
        raise ValueError("Select spot or futures and a symbol listed in SYMBOL.")
    if family is not None and family not in FAMILIES:
        raise ValueError("Unknown paper entry family")
    if policy and (not family or policy not in POLICIES):
        raise ValueError("Select a research entry family before choosing its exit policy.")
    if balance is not None:
        settings = settings.with_overrides({"PAPER": {"INITIAL_BALANCE": balance}})
    worker = settings.worker_plan()[symbol] if market == "futures" else None
    interval = worker.interval if worker else settings.INTERVAL
    Dataset(market, symbol, interval)
    data = settings.to_dict()
    filters = data["portfolio_filters"].get(market, {}).get(symbol)
    if not filters:
        raise ValueError(f"Set portfolio_filters.{market}.{symbol} before starting paper trading.")
    if worker:
        data["RISK"]["RISK_PER_TRADE"] = worker.risk_per_trade
    profile = worker.profile if worker else settings.strategy.spot
    return {
        "market": market, "SYMBOL": symbol, "INTERVAL": interval,
        "POLL_SECONDS": settings.POLL_SECONDS, "LOOKBACK": max(settings.LOOKBACK, 205), "RISK": data["RISK"],
        "profile": None if family else profile,
        "strategy": None if family else strategy_factory(data, market, profile).to_dict(),
        "family": family, "policy": (policy or "atr") if family else None,
        "BACKTEST": {**filters, "INITIAL_BALANCE": settings.PAPER.INITIAL_BALANCE,
                     "TAKER_FEE": settings.BACKTEST.TAKER_FEE, "SLIPPAGE_BPS": settings.BACKTEST.SLIPPAGE_BPS},
    }


def simulator(config):
    broker = SimulationBroker(config)
    profile = config["strategy"]
    strategy = make_profile(**profile)() if profile else None
    if config["market"] == "spot":
        return SpotBacktester(broker, strategy, None, config)
    return Backtester(RiskManager(broker), broker, strategy, None, config)


def benchmark(config, before, snapshot):
    """Measure up to 3,000 preceding evaluation bars. Never include paper-period prices."""
    step = pd.Timedelta(config["INTERVAL"])
    first = config["LOOKBACK"]

    def prior(raw):
        raw = raw.loc[raw.index + step <= before].tail(3000 + first + 199)
        if len(raw) < first + 201 or not raw.index.to_series().diff().iloc[1:].eq(step).all():
            raise ValueError("Insufficient continuous history before account creation")
        frame = add_indicators(raw)
        if len(frame) < first + 2:
            raise ValueError("Insufficient indicator history")
        return frame

    try:
        data = HistoricalData(config["market"])
        frame = prior(data.latest_df(config["SYMBOL"], config["INTERVAL"]))
        source = "local history"
    except (OSError, ValueError):
        frame = prior(snapshot)
        source = "public candles"
    tester = simulator(config)
    if config["family"]:
        entries = entry_signals(frame, config["INTERVAL"])[config["family"]]
        trades, _ = tester.simulate_signals(frame, first, entries, config["policy"])
    else:
        trades, _ = tester._simulate_bars(frame, first, False)
    closed = [t for t in trades if t["exit_reason"] != "end_of_data"]
    return {"source": source, "start": str(frame.index[first]), "end": str(frame.index[-1] + step),
            **summarize(closed)}
