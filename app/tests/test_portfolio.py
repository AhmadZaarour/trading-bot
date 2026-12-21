import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from engine.engine import Engine
from engine.portfolio import Portfolio


RULES = {"MAX_POSITIONS": 2, "MAX_PORTFOLIO_RISK": 0.04, "MAX_MARGIN_FRACTION": 0.5,
         "RISK_PER_TRADE": 0.02, "MAX_LEVERAGE": 5}
FILTERS = {"stepSize": 0.01, "minQty": 0.01, "minNotional": 5, "tickSize": 0.01}


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        self.book = Portfolio(RULES)

    def reserve(self, symbol, stop=98, free=1000):
        return self.book.reserve(symbol, 1000, free, 100, stop, 100, FILTERS)

    def test_simultaneous_claims_and_reuse(self):
        barrier = threading.Barrier(8, timeout=4)

        def claim(symbol):
            barrier.wait()
            return self.reserve(symbol)

        with ThreadPoolExecutor(8) as pool:
            sizes = list(pool.map(claim, range(8)))
        self.assertEqual(sum(q > 0 for q in sizes), 2)
        active = self.book.reservations
        self.assertEqual(len(active), 2)
        self.assertLessEqual(sum(x.risk for x in active.values()), 40)
        self.assertLessEqual(sum(x.margin for x in active.values()), 500)
        self.book.release(next(iter(active)))
        self.assertGreater(self.reserve("next"), 0)

    def test_risk_caps_and_duplicate_symbol(self):
        self.book = Portfolio(dict(RULES, MAX_PORTFOLIO_RISK=0.03, MAX_POSITIONS=4))
        first = self.reserve("first")
        self.assertEqual(self.reserve("first"), 0)
        second = self.reserve("second")
        self.assertTrue(0 < second < first)
        self.assertEqual(self.reserve("third"), 0)
        self.assertLessEqual(sum(x.risk for x in self.book.reservations.values()), 30)

    def test_margin_and_minimum_size(self):
        self.assertEqual(self.reserve("dust", free=0.5), 0)
        self.assertGreater(self.reserve("first", stop=99.99), 0)
        self.assertEqual(self.reserve("second", stop=99.99), 0)
        self.assertLessEqual(self.book.reservations["first"].margin, 500)
        self.assertGreater(self.book.reservations["first"].margin, 499)
        self.assertEqual(self.reserve("bad", free=float("nan")), 0)

    def test_reprice_reduced_fill_and_keep_overrun_until_flat(self):
        qty = self.reserve("first")
        old = self.book.reservations["first"]
        self.book.confirm("first", 100, 98, qty / 2)
        self.assertLess(self.book.reservations["first"].risk, old.risk / 2)
        with self.assertRaisesRegex(RuntimeError, "exceeds"):
            self.book.confirm("first", 105, 98, qty)
        self.assertGreater(self.book.reservations["first"].risk, 40)
        self.assertEqual(self.reserve("second"), 0)

    def test_invalid_limits(self):
        for key, value in [("MAX_POSITIONS", 0), ("MAX_PORTFOLIO_RISK", 0.01),
                           ("MAX_MARGIN_FRACTION", 1.5), ("MAX_LEVERAGE", -1)]:
            with self.assertRaises(ValueError):
                Portfolio(dict(RULES, **{key: value}))

    def test_failed_close_retains_capacity(self):
        broker = Mock()
        engine = Engine(None, broker, None, None, "A", "1h", 250, 5, 0.02, 20, 30,
                        portfolio=self.book)
        self.reserve("A")
        engine.open_trade = {"symbol": "A"}
        broker.close_all_positions.side_effect = RuntimeError("not flat")
        with patch("engine.engine.time.sleep"), self.assertLogs("engine.engine"), self.assertRaises(RuntimeError):
            engine._close()
        self.assertIn("A", self.book.reservations)
        broker.close_all_positions.side_effect = None
        engine._close()
        self.assertFalse(self.book.reservations)

    def test_no_fill_releases_reservation(self):
        broker = Mock()
        broker.get_filters.return_value = FILTERS
        broker.round_tick.side_effect = lambda price, tick: price
        broker.get_funds.return_value = (1000, 1000)
        risk = Mock()
        risk.safe_position_size.return_value = 10
        risk.try_market_order_with_backoff.return_value = None
        engine = Engine(None, broker, risk, None, "A", "1h", 250, 5, 0.02, 20, 30,
                        portfolio=self.book)
        engine._enter({"signal": "long", "entry": 100, "sl": 98, "tp": 105})
        risk.try_market_order_with_backoff.assert_called_once()
        self.assertFalse(self.book.reservations)
        self.assertIsNone(engine.open_trade)
