"""Synchronized, single-market simulations with one balance and one exposure book."""

import pandas as pd

from backtest.offline import HistoricalData, SimulationBroker
from backtest.runner import Backtester
from engine.risk import RiskManager
from indicators.features import add_indicators
from strategy.profiles import strategy_factory


class PortfolioBacktester(Backtester):
    def __init__(self, market, config):
        if market not in ("spot", "futures"):
            raise ValueError("Expected spot or futures")
        self.market = f"{market.title()} portfolio"
        self.symbols = config["SYMBOL"]
        if not isinstance(self.symbols, list) or len(self.symbols) < 2 or len(set(self.symbols)) != len(self.symbols):
            raise ValueError("Portfolio runs require multiple distinct symbols")
        broker = SimulationBroker(config, market)
        data = HistoricalData(market, config["BACKTEST"]["DATA_SOURCE"])
        if market == "spot":
            # Reserve the full purchase value and execution costs against cash.
            self.sides = ("long",)
            config = dict(config, RISK=dict(config["RISK"], MAX_LEVERAGE=1, MAX_MARGIN_FRACTION=1))
        super().__init__(RiskManager(broker), broker, None, data, config)
        workers = config.get("futures_workers", {}) if market == "futures" else {}
        self.profiles = {}
        self.factories = {}
        for symbol in self.symbols:
            worker = workers.get(symbol, {})
            name = worker.get("profile", config["strategy"][market])
            self.profiles[symbol] = name
            self.factories[symbol] = strategy_factory(config, market, name)
            self.risk_by_symbol[symbol] = worker.get("risk_per_trade", self.risk_per_trade)

    def _aligned_frames(self, start, end):
        raw = {s: self._history(s, end) for s in self.symbols}
        for symbol, frame in raw.items():
            if frame.empty:
                raise ValueError(f"No usable history for {symbol} before END")
        # Warm up on the same continuous time range for every symbol.
        left = max(frame.index[0] for frame in raw.values())
        right = min(frame.index[-1] for frame in raw.values())
        common = pd.date_range(left, right, freq=pd.Timedelta(self.interval))
        if len(common) < self.lookback + 2:
            raise ValueError("Too few overlapping candles. Check coverage, LIMIT and dates.")
        frames = {}
        for symbol, frame in raw.items():
            window = frame.loc[left:right]
            if len(window) != len(common) or not window.index.isin(common).all():
                raise ValueError(f"{symbol} has gaps in the shared window. Update history in menu 10.")
            frames[symbol] = add_indicators(window)
        index = frames[self.symbols[0]].index
        if any(not frame.index.equals(index) for frame in frames.values()):
            raise ValueError("Indicator history differs across pairs. Check data for gaps.")
        first = self.lookback
        if start is not None:
            first = max(first, index.searchsorted(pd.Timestamp(start)))
        if len(index) < first + 2:
            raise ValueError("Need two shared bars after warmup. Check START, END, LIMIT and LOOKBACK.")
        self.bar_times = index[first:]
        return frames, first

    def simulate(self, *, start=None, end=None, verbose=True):
        self._reset()
        frames, first = self._aligned_frames(start, end)
        strategies = {s: factory() for s, factory in self.factories.items()}
        filters = {s: self.broker.get_filters(s) for s in self.symbols}
        self.peak_positions = 0
        self.unfilled = dict.fromkeys(self.symbols, 0)
        positions = {}
        pending = {}
        if verbose:
            print(f"{self.market} {self.interval} · {self.bar_times[0]} to {self.bar_times[-1]} UTC "
                  f"({len(self.bar_times)} shared bars)")

        for i in range(first, first + len(self.bar_times)):
            last = i == first + len(self.bar_times) - 1
            rows = {s: frame.iloc[i] for s, frame in frames.items()}

            # Admit all next-open fills in configured order before using any
            # intrabar prices. Proceeds from this bar's exits cannot fund its opens.
            for symbol, signal in pending.items():
                # Match the live risk budget. Unrealized gains cannot fund new risk.
                open_pnl = sum(self._unrealized(t, rows[s]["open"]) for s, t in positions.items())
                equity = self.balance + min(0., open_pnl)
                trade = self._open_trade(signal, rows[symbol], i, filters[symbol], symbol, equity)
                if trade is None:
                    self.unfilled[symbol] += 1
                else:
                    positions[symbol] = trade
            pending.clear()
            self.peak_positions = max(self.peak_positions, len(positions))

            for symbol, trade in list(positions.items()):
                trade["bars_open"] += 1
                price, reason = self._resolve_exit(trade, rows[symbol], last)
                if price is not None:
                    trade["exit_reason"] = reason
                    self._close_trade(trade, price, frames[symbol], i)
                    del positions[symbol]

            equity = self.balance + sum(self._unrealized(t, rows[s]["close"]) for s, t in positions.items())
            self.equity_curve.append(equity)
            if last or equity <= 0:
                continue
            for symbol in self.symbols:
                if symbol in positions:
                    continue
                signal = strategies[symbol].test_evaluate(frames[symbol].iloc[:i + 1], i)
                if signal and signal.get("signal") in self.sides:
                    pending[symbol] = signal

        return self.trades, self.equity_curve
