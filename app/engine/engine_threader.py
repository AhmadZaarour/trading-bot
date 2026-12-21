"""Coordinate one futures testnet worker per configured symbol."""

import logging
import threading
from contextlib import ExitStack

from engine.broker import BinanceFuturesBroker
from engine.data import BinanceDataProvider
from engine.engine import Engine
from engine.risk import RiskManager


log = logging.getLogger(__name__)


def configured_symbols(value):
    """Normalize the legacy single-symbol setting and reject duplicate workers."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not value:
        raise ValueError("SYMBOL must be a symbol or a nonempty list of symbols")
    symbols = []
    for item in value:
        if not isinstance(item, str) or not item.strip().isalnum():
            raise ValueError(f"Invalid SYMBOL entry: {item!r}")
        symbol = item.strip().upper()
        if symbol in symbols:
            raise ValueError(f"Duplicate symbol: {symbol}")
        symbols.append(symbol)
    return tuple(symbols)


class EngineThreader(threading.Thread):
    """One-shot supervisor. Run synchronously in the CLI to propagate failures."""

    def __init__(self, config, strategy_factory):
        super().__init__(name="futures-supervisor")
        self.symbols = configured_symbols(config["SYMBOL"])
        if any(not symbol.endswith("USDT") or symbol == "USDT" for symbol in self.symbols):
            raise ValueError("Futures workers require USDT pairs")
        if not callable(strategy_factory):
            raise TypeError("Pass a strategy factory, e.g. SimpleStrategy")
        self.strategy_factory = strategy_factory
        risk = config["RISK"]
        self.settings = dict(
            interval=config["INTERVAL"],
            lookback=config["LOOKBACK"],
            max_leverage=risk["MAX_LEVERAGE"],
            risk_per_trade=risk["RISK_PER_TRADE"],
            max_bars_per_trade=risk["MAX_BARS_PER_TRADE"],
            pol_seconds=config["POLL_SECONDS"],
        )
        self.stop_event = threading.Event()
        self._ready = threading.Event()
        self.engines = {}
        self.workers = {}
        self.errors = {}
        self._error_lock = threading.Lock()

    def stop(self):
        """Wake every worker. Only its own worker may close a position."""
        self.stop_event.set()

    def _prepare(self, symbol, resources):
        # A requests session and the broker's exit-order IDs belong to one worker.
        broker = BinanceFuturesBroker(testnet=True)
        resources.callback(broker.client.close_connection)
        broker.get_filters(symbol)
        broker.check_entry(symbol)
        data = BinanceDataProvider(testnet=True)
        resources.callback(data.client.close_connection)
        return Engine(
            data=data, broker=broker, risk=RiskManager(broker),
            strategy=self.strategy_factory(), symbol=symbol,
            stop_event=self.stop_event, **self.settings,
        )

    def _work(self, engine):
        self._ready.wait()
        if self.stop_event.is_set():
            return
        try:
            engine.run()
        except BaseException as exc:
            with self._error_lock:
                self.errors[engine.symbol] = exc
            log.exception("%s: futures worker failed", engine.symbol)
        finally:
            self.stop()

    def run(self):
        if self.stop_event.is_set():
            return
        log.info("Starting futures testnet for %s", ", ".join(self.symbols))
        if len(self.symbols) > 1:
            log.warning("Risk is per trade. There is no account-wide risk cap.")
        with ExitStack() as resources:
            try:
                # No worker can place an order until every symbol passes preflight
                # and every thread starts successfully.
                for symbol in self.symbols:
                    if self.stop_event.is_set():
                        return
                    self.engines[symbol] = self._prepare(symbol, resources)
                for symbol, engine in self.engines.items():
                    if self.stop_event.is_set():
                        return
                    worker = threading.Thread(
                        name=f"futures-{symbol}", target=self._work, args=(engine,), daemon=False
                    )
                    worker.start()
                    self.workers[symbol] = worker
            except BaseException:
                self.stop()
                raise
            finally:
                self._ready.set()
                for worker in self.workers.values():
                    worker.join()

        if self.errors:
            failed = ", ".join(sorted(self.errors))
            raise RuntimeError(f"Futures workers failed: {failed}") from next(iter(self.errors.values()))
