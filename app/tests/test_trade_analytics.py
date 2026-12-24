"""Verify trade attribution, including ambiguous candle paths and undefined ratios."""

import json
import unittest

import pandas as pd

from backtest.analytics import GROUPS, analytics_rows, analyze, format_analytics, trade_details
from backtest.conditions import WINDOW


def candles(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                        index=pd.date_range("2025-01-05 23:00", periods=len(rows), freq="h"))


def closed(frame, side="long", reason="stop", quote=90., first=1, entry=100., exit_fill=None):
    qty = 2.
    fill = quote if exit_fill is None else exit_fill
    gross = (fill - entry) * qty * (1 if side == "long" else -1)
    trade = dict(symbol="BTCUSDT", entry_i=first, entry_time=frame.index[first], exit_time=frame.index[-1],
                 entry=entry, qty=qty, side=side, risk_per_unit=10., sizing_balance=1000.,
                 bars_open=len(frame) - first, exit_reason=reason, entry_fee=.25, exit_fee=.25,
                 gross_pnl=gross, pnl=gross - .5, result="win" if gross > .5 else "loss")
    trade.update(trade_details(trade, frame, len(frame) - 1, quote))
    return trade


FLAT = (100., 100., 100., 100.)


class AnalyticsTests(unittest.TestCase):
    def test_stop_candle_discards_unordered_extremes(self):
        trade = closed(candles([FLAT, (100, 250, 1, 150)]))
        self.assertEqual((trade["mae"], trade["mfe"]), (20., 0.))
        self.assertEqual((trade["mae_r"], trade["mae_pct"]), (1., 10.))
        self.assertAlmostEqual(trade["net_r"], -1.025)
        self.assertEqual(trade["risk_fraction"], .02)
        self.assertEqual(trade["regime"], "unknown")

    def test_short_target_preserves_prior_bars_and_exit_open(self):
        trade = closed(candles([FLAT, (100, 104, 93, 101), (106, 130, 50, 80)]),
                       "short", "target", 90.)
        self.assertEqual((trade["mae_r"], trade["mfe_r"]), (.6, 1.))
        self.assertEqual((trade["mae_pct"], trade["mfe_pct"]), (6., 10.))
        trade = closed(candles([FLAT, (100, 104, 93, 101), (115, 150, 40, 70)]),
                       "short", "stop", 115.)
        self.assertEqual((trade["mae_r"], trade["mfe_r"]), (1.5, .7))

    def test_final_close_includes_whole_bar_and_costs_reconcile(self):
        for reason in ("timeout", "end_of_data"):
            trade = closed(candles([FLAT, (100, 109, 96, 105)]), reason=reason,
                           entry=100.25, quote=105., exit_fill=104.75)
            self.assertEqual((trade["mae"], trade["mfe"]), (8.5, 17.5))
            self.assertEqual(trade["quote_pnl"], 10.)
            self.assertEqual(trade["slippage_cost"], 1.)
            self.assertEqual(trade["pnl"], trade["quote_pnl"] - trade["fees"] - trade["slippage_cost"])

    def test_signal_regime_precedes_fill_and_time_groups_use_entry_utc(self):
        data = candles([FLAT] * (WINDOW + 2))
        data = data.assign(atr=1., adx=30., ema_20=110., ema_50=105.)
        data.loc[data.index[-1], "atr"] = 100
        trade = closed(data, first=WINDOW + 1)
        self.assertEqual(trade["regime"], "uptrend")
        self.assertEqual(trade["signal_time"], data.index[-2])
        self.assertEqual((trade["entry_weekday_utc"], trade["entry_hour_utc"]), ("Monday", 0))

    def test_factor_expectancy_sizing_streak_and_break_even(self):
        frame = candles([FLAT, FLAT])
        trades = []
        for i, pnl in enumerate([-2., -1., 0., -2., 10., -1.]):
            risk = 10. if pnl > 0 else 20.
            trade = closed(frame)
            trade.update(pnl=pnl, initial_risk=risk, net_r=pnl / risk,
                         exit_time=frame.index[-1] + pd.Timedelta(hours=i))
            trades.append(trade)
        stats = analyze(trades[::-1])["overall"]
        self.assertAlmostEqual(stats["profit_factor"], 10 / 6)
        self.assertAlmostEqual(stats["expectancy"], 4 / 6)
        self.assertAlmostEqual(stats["expectancy_r"], .7 / 6)
        self.assertAlmostEqual(stats["risk_weighted_r"], 4 / 110)
        self.assertEqual(stats["max_consecutive_losses"], 2)
        self.assertEqual(stats["breakevens"], 1)

    def test_group_totals_and_zero_denominators(self):
        frame = candles([FLAT, FLAT])
        loss = closed(frame)
        win = closed(frame, "short", "target", 90.)
        result = analyze([loss, win])
        for field in GROUPS:
            self.assertEqual(sum(r["trades"] for r in result[field].values()), 2)
            self.assertAlmostEqual(sum(r["net_pnl"] for r in result[field].values()), -1.)
        self.assertEqual(result["side"]["long"]["profit_factor"], 0)
        self.assertIsNone(result["side"]["short"]["profit_factor"])
        self.assertIn("∞", format_analytics(result))
        self.assertIn("00:00", format_analytics(result))
        json.dumps(result, allow_nan=False)
        empty = analyze([])
        self.assertIsNone(empty["overall"]["expectancy"])
        self.assertEqual(len(list(analytics_rows(empty))), 1)
        self.assertIn("No closed trades", format_analytics(empty))
