import math

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from backtest.analytics import analyze, format_analytics, trade_details
from backtest.exits import POLICIES, bracket, manage_exit
from engine.portfolio import Portfolio
from engine.precision import floor_step
from indicators.features import add_indicators


class Backtester:
    """Single-position, next-open simulation shared by futures and spot."""

    market = "Futures"
    sides = ("long", "short")

    def __init__(self, risk, broker, strategy, data, config, initial_balance=None):
        self.risk = risk
        self.broker = broker
        self.strategy = strategy
        self.data = data
        settings = config.get("BACKTEST", {})
        if initial_balance is None:
            initial_balance = settings.get("INITIAL_BALANCE", 1000)
        self.initial_balance = float(initial_balance)
        self.leverage = config["RISK"].get("MAX_LEVERAGE", 1)
        self.risk_per_trade = config["RISK"]["RISK_PER_TRADE"]
        self.max_bars = config["RISK"]["MAX_BARS_PER_TRADE"]
        self.symbol = config["SYMBOL"]
        self.interval = config["INTERVAL"]
        self.lookback = config["LOOKBACK"]
        self.limit = settings.get("LIMIT")
        self.start = settings.get("START")
        self.end = settings.get("END")
        self.slippage_bps = float(settings.get("SLIPPAGE_BPS", 5))
        self.taker_fee = float(settings.get("TAKER_FEE", 0.0004))
        self.slippage_pct = self.slippage_bps / 10000
        if self.initial_balance <= 0 or self.max_bars < 1 or self.lookback < 0:
            raise ValueError("Invalid balance, holding period or lookback")
        if not 0 <= self.taker_fee < 1 or not 0 <= self.slippage_pct < 1:
            raise ValueError("Invalid fee or slippage")
        self.risk_settings = config["RISK"]
        self.risk_by_symbol = {}
        self._reset()

    def _reset(self):
        self.portfolio = Portfolio(
            self.risk_settings, risk_by_symbol=self.risk_by_symbol,
            fee=self.taker_fee, slippage=self.slippage_pct,
        ) if self.risk is not None else None
        self.balance = self.initial_balance
        self.equity_curve = [self.balance]
        self.trades = []
        self.bar_times = pd.DatetimeIndex([])

    def _history(self, symbol, end):
        df = self.data.latest_df(symbol=symbol, interval=self.interval, limit=self.limit)
        # Use earlier candles for indicator warmup only. New periods start
        # flat with fresh capital and never see candles at or beyond end.
        if end is not None:
            df = df.loc[df.index < pd.Timestamp(end)]
        return df

    def simulate(self, *, start=None, end=None, verbose=True):
        self._reset()
        df = self._history(self.symbol, end)
        if df.empty:
            return self.trades, self.equity_curve
        df = add_indicators(df)
        first = self.lookback
        if start is not None:
            first = max(first, df.index.searchsorted(pd.Timestamp(start)))
        if len(df) <= first:
            return self.trades, self.equity_curve
        return self._simulate_bars(df, first, verbose)

    def simulate_signals(self, df, first, directions, policy):
        """Run one independent research treatment with precomputed causal directions."""
        if first < 1 or first + 1 >= len(df) or not directions.index.equals(df.index):
            raise ValueError("Need aligned signals and at least two evaluation bars after warmup")
        if policy not in POLICIES or not directions.isin((-1, 0, 1)).all():
            raise ValueError("Expected a known exit policy and directions of -1, 0 or 1")
        self._reset()
        return self._simulate_bars(df, first, False, directions.to_numpy(), policy)

    def _simulate_bars(self, df, first, verbose, directions=None, policy=None):
        self.bar_times = df.index[first:]
        if verbose:
            print(f"{self.market} {self.symbol} {self.interval}: "
                  f"{df.index[first]} to {df.index[-1]} ({len(df) - first} bars)")
        filters = self.broker.get_filters(self.symbol)
        trade = pending = None
        for i in range(first, len(df)):
            if trade is not None or pending is not None:
                row = df.iloc[i]
            if pending is not None:
                if policy is not None:
                    fill = self._apply_slippage(float(row["open"]), pending, is_entry=True)
                    pending = bracket(policy, pending, fill, float(df["atr"].iloc[i - 1]))
                trade = self._open_trade(pending, row, i, filters, self.symbol, self.balance)
                if trade is not None and policy is not None:
                    trade.update(exit_policy=policy, initial_sl=trade["sl"])
                pending = None

            # Protection is active immediately after filling at the open.
            if trade is not None:
                trade["bars_open"] += 1
                last = i == len(df) - 1
                if policy is None:
                    exit_price, reason = self._resolve_exit(trade, row, last)
                else:
                    exit_price, reason = manage_exit(self, policy, trade, row, last, filters)
                if exit_price is not None:
                    trade["exit_reason"] = reason
                    self._close_trade(trade, exit_price, df, i)
                    trade = None

            equity = self.balance
            if trade is not None:
                equity += self._unrealized(trade, row["close"])
            elif self.balance > 0 and i + 1 < len(df):
                # Restrict the strategy to information available at this close.
                if directions is None:
                    signal = self.strategy.test_evaluate(df.iloc[:i + 1], i)
                    if signal and signal.get("signal") in self.sides:
                        pending = signal
                elif directions[i]:
                    side = "long" if directions[i] > 0 else "short"
                    if side in self.sides:
                        pending = side
            self.equity_curve.append(equity)

        return self.trades, self.equity_curve

    def _open_trade(self, signal, row, i, filters, symbol, equity):
        self.rejection_reason = "invalid_levels"
        if any(signal.get(k) is None for k in ("entry", "sl", "tp")):
            return None
        side = signal["signal"]
        sl, tp = float(signal["sl"]), float(signal["tp"])
        quote = float(row["open"])
        entry = self._apply_slippage(quote, side, is_entry=True)
        if not all(math.isfinite(x) and x > 0 for x in (sl, tp, entry, quote)):
            return None
        if filters.get("tickSize"):
            sl = floor_step(sl, filters["tickSize"])
            tp = floor_step(tp, filters["tickSize"])
        if min(sl, tp) <= 0 or not all(
            self._valid_trade_levels(side, price, sl, tp)
            for price in (float(signal["entry"]), quote, entry)
        ):
            return None

        qty = self._size_position(entry, sl, filters, symbol, equity)
        if qty <= 0 or qty * entry < (filters.get("minNotional") or 0):
            self.rejection_reason = "risk_or_order_filters"
            return None
        fee = self._calc_fee(entry, qty)
        self.balance -= fee
        return {
            "symbol": symbol, "side": side, "entry": entry, "sl": sl, "tp": tp, "bars_open": 0,
            "qty": qty, "entry_i": i, "entry_fee": fee, "entry_time": row.name,
            "risk_per_unit": abs(entry - sl), "sizing_balance": equity,
        }

    def _size_position(self, entry, sl, filters, symbol, equity):
        qty = self.risk.safe_position_size(
            entry, sl, equity, filters, self.leverage, self.risk_by_symbol.get(symbol, self.risk_per_trade),
            taker_fee=self.taker_fee, slippage_pct=self.slippage_pct,
        )

        # Simulations size at the known slipped fill, so no pending-entry buffer.
        return self.portfolio.reserve(
            symbol, equity, self.balance, entry, sl, qty, filters, pending=False
        )

    def _resolve_exit(self, trade, row, last):
        # The open is known before either extreme. For an ambiguous intrabar
        # path, assume the stop was hit first. Time exits execute at the close.
        long = trade["side"] == "long"
        sl, tp = trade["sl"], trade["tp"]
        opening = float(row["open"])
        if (long and opening <= sl) or (not long and opening >= sl):
            return opening, "stop"
        if (long and opening >= tp) or (not long and opening <= tp):
            return opening, "target"
        if (long and row["low"] <= sl) or (not long and row["high"] >= sl):
            return sl, "stop"
        if (long and row["high"] >= tp) or (not long and row["low"] <= tp):
            return tp, "target"
        if trade["bars_open"] >= self.max_bars:
            return float(row["close"]), "timeout"
        if last:
            return float(row["close"]), "end_of_data"
        return None, None

    # ------------------------- Reporting -------------------------

    def run(self):
        trades, equity_curve = self.simulate(start=self.start, end=self.end)
        if len(equity_curve) < 3:
            raise ValueError("Need at least two bars after warmup. Check START, END, LIMIT and LOOKBACK.")

        if not trades:
            print("No trades executed.")
            return

        df = pd.DataFrame(trades)

        analysis = analyze(trades)
        stats = analysis["overall"]
        final_balance = equity_curve[-1] if equity_curve else self.initial_balance
        total_profit = final_balance - self.initial_balance
        roi = (total_profit / self.initial_balance) * 100 if self.initial_balance > 0 else 0

        eq = np.array(equity_curve, dtype=float)
        peaks = np.maximum.accumulate(eq)
        drawdowns = peaks - eq
        max_dd = float(drawdowns.max()) if len(drawdowns) > 0 else 0.0
        max_dd_pct = float((drawdowns / peaks).max()) * 100

        returns = np.diff(eq) / eq[:-1] if np.all(eq[:-1] > 0) else np.array([])
        sharpe = None
        if len(returns) > 1 and returns.std(ddof=1) > 0:
            periods = pd.Timedelta(days=365) / pd.Timedelta(self.interval)
            sharpe = returns.mean() / returns.std(ddof=1) * np.sqrt(periods)

        print(f"\n=== {self.market} Backtest Report ===")
        print(f"Total trades: {stats['trades']}")
        print(f"Wins: {stats['wins']} | Losses: {stats['losses']} | Breakevens: {stats['breakevens']}")
        print(f"Win rate: {stats['win_rate']:.2%}")
        print(f"Initial balance: ${self.initial_balance:,.2f}")
        print(f"Final balance:   ${final_balance:,.2f}")
        print(f"Total profit:    ${total_profit:,.2f}")
        print(f"ROI: {roi:.2f}%")
        print(f"Max drawdown (USDT): {max_dd:,.2f}")
        print(f"Max drawdown (% of peak): {max_dd_pct:.2f}%")
        print(f"Annualized Sharpe: {sharpe:.2f}" if sharpe is not None else "Annualized Sharpe: N/A")
        print(format_analytics(analysis))

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

        ax1.plot(eq, label="Equity")
        ax1.set_ylabel("Equity (USDT)")
        ax1.set_title("Equity Curve")
        ax1.legend()
        ax1.grid(True, linestyle="--", alpha=0.5)

        ax2.plot(drawdowns, label="Drawdown")
        ax2.fill_between(range(len(drawdowns)), drawdowns, 0, alpha=0.3)
        ax2.set_ylabel("Drawdown (USDT)")
        ax2.set_title("Drawdowns")
        ax2.legend()
        ax2.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        if plt.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)

        return df

    # ------------------------- Trade Mechanics -------------------------

    @staticmethod
    def _unrealized(trade, price):
        direction = 1 if trade["side"] == "long" else -1
        return direction * (float(price) - trade["entry"]) * trade.get("remaining_qty", trade["qty"])

    def _close_trade(self, trade, exit_price, df, i):
        # Exit action depends on side: long exit = SELL, short exit = BUY
        exec_exit = self._apply_slippage(exit_price, side=trade["side"], is_entry=False)

        gross_pnl = self._unrealized(trade, exec_exit)

        exit_fee = self._calc_fee(exec_exit, trade.get("remaining_qty", trade["qty"]))

        # Balance already paid entry_fee on entry; add (gross - exit_fee) now
        self.balance += (gross_pnl - exit_fee)

        # A partial fill was already settled in the wallet. Aggregate both legs only for reporting.
        gross_pnl += trade.get("partial_gross", 0.)
        exit_fee += trade.get("partial_fee", 0.)
        net_pnl = (gross_pnl - exit_fee) - float(trade.get("entry_fee", 0.0))

        trade["exit_price"] = exec_exit
        trade["exit_time"] = df.index[i]
        trade["gross_pnl"] = gross_pnl
        trade["exit_fee"] = exit_fee
        trade["pnl"] = net_pnl
        trade["result"] = "win" if net_pnl > 0 else "loss" if net_pnl < 0 else "breakeven"

        trade.update(trade_details(trade, df, i, exit_price))
        self.trades.append(trade)
        if self.portfolio:
            self.portfolio.release(trade["symbol"])

    def _valid_trade_levels(self, side: str, entry: float, sl: float, tp: float) -> bool:
        if side == "long":
            return sl < entry < tp
        return tp < entry < sl

    def _apply_slippage(self, price: float, side: str, is_entry: bool) -> float:
        """
        Adverse slippage based on the actual action:
        - Long entry = BUY, long exit = SELL
        - Short entry = SELL, short exit = BUY
        BUY slips up, SELL slips down.
        """
        if self.slippage_pct <= 0:
            return price

        is_buy = (side == "long" and is_entry) or (side == "short" and not is_entry)
        return price * (1 + self.slippage_pct) if is_buy else price * (1 - self.slippage_pct)

    def _calc_fee(self, price: float, qty: float) -> float:
        if self.taker_fee <= 0:
            return 0.0
        return price * qty * self.taker_fee
