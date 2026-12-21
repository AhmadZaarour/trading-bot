import math

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yaml

from engine.portfolio import Portfolio
from engine.precision import floor_step
from indicators.features import add_indicators


class Backtester:
    """Single-position, next-open simulation shared by futures and spot."""

    market = "Futures"
    sides = ("long", "short")

    def __init__(self, risk, broker, strategy, data, config, initial_balance=1000):
        self.risk = risk
        self.broker = broker
        self.strategy = strategy
        self.data = data
        self.initial_balance = float(initial_balance)
        self.leverage = config["RISK"].get("MAX_LEVERAGE", 1)
        self.risk_per_trade = config["RISK"]["RISK_PER_TRADE"]
        self.max_bars = config["RISK"]["MAX_BARS_PER_TRADE"]
        self.symbol = config["SYMBOL"]
        self.interval = config["INTERVAL"]
        self.lookback = config["LOOKBACK"]
        settings = config.get("BACKTEST", {})
        self.limit = settings.get("LIMIT")
        self.slippage_bps = float(settings.get("SLIPPAGE_BPS", 5))
        self.taker_fee = float(settings.get("TAKER_FEE", 0.0004))
        self.slippage_pct = self.slippage_bps / 10000
        if self.initial_balance <= 0 or self.max_bars < 1 or self.lookback < 0:
            raise ValueError("Invalid balance, holding period or lookback")
        if not 0 <= self.taker_fee < 1 or not 0 <= self.slippage_pct < 1:
            raise ValueError("Invalid fee or slippage")
        self.portfolio = Portfolio(
            config["RISK"], fee=self.taker_fee, slippage=self.slippage_pct
        ) if risk is not None else None
        self._reset()

    def _reset(self):
        if self.portfolio:
            self.portfolio.release(self.symbol)
        self.balance = self.initial_balance
        self.equity_curve = [self.balance]
        self.trades = []

    def simulate(self, *, start=None, end=None, verbose=True):
        self._reset()
        df = self.data.latest_df(symbol=self.symbol, interval=self.interval, limit=self.limit)
        # Use earlier candles for indicator warmup only. New periods start
        # flat with fresh capital and never see candles at or beyond end.
        if end is not None:
            df = df.loc[df.index < pd.Timestamp(end)]
        if df.empty:
            return self.trades, self.equity_curve
        df = add_indicators(df)
        first = self.lookback
        if start is not None:
            first = max(first, df.index.searchsorted(pd.Timestamp(start)))
        if len(df) <= first:
            return self.trades, self.equity_curve
        if verbose:
            print(f"{self.market} {self.symbol} {self.interval}: "
                  f"{df.index[first]} to {df.index[-1]} ({len(df) - first} bars)")
        filters = self.broker.get_filters(self.symbol)
        trade = pending = None
        for i in range(first, len(df)):
            row = df.iloc[i]
            if pending is not None:
                trade = self._open_trade(pending, row, i, filters)
                pending = None

            # Protection is active immediately after filling at the open.
            if trade is not None:
                trade["bars_open"] += 1
                exit_price, reason = self._resolve_exit(trade, row, i == len(df) - 1)
                if exit_price is not None:
                    trade["exit_reason"] = reason
                    self._close_trade(trade, exit_price, df, i)
                    trade = None

            equity = self.balance
            if trade is not None:
                direction = 1 if trade["side"] == "long" else -1
                equity += direction * (float(row["close"]) - trade["entry"]) * trade["qty"]
            elif self.balance > 0 and i + 1 < len(df):
                # Restrict the strategy to information available at this close.
                signal = self.strategy.test_evaluate(df.iloc[:i + 1], i)
                if signal and signal.get("signal") in self.sides:
                    pending = signal
            self.equity_curve.append(equity)

        return self.trades, self.equity_curve

    def _open_trade(self, signal, row, i, filters):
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

        qty = self._size_position(entry, sl, filters)
        if qty <= 0 or qty * entry < (filters.get("minNotional") or 0):
            return None
        fee = self._calc_fee(entry, qty)
        self.balance -= fee
        return {
            "side": side, "entry": entry, "sl": sl, "tp": tp, "bars_open": 0,
            "qty": qty, "entry_i": i, "entry_fee": fee, "entry_time": row.name,
            "risk_per_unit": abs(entry - sl),
        }

    def _size_position(self, entry, sl, filters):
        qty = self.risk.safe_position_size(
            entry, sl, self.balance, filters, self.leverage, self.risk_per_trade,
            taker_fee=self.taker_fee, slippage_pct=self.slippage_pct,
        )

        # Simulations size at the known slipped fill, so no pending-entry buffer.
        return self.portfolio.reserve(
            self.symbol, self.balance, self.balance, entry, sl, qty, filters, pending=False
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
        trades, equity_curve = self.simulate()

        if not trades:
            print("No trades executed.")
            return

        df = pd.DataFrame(trades)

        wins = df[df["pnl"] > 0].shape[0]
        losses = df[df["pnl"] < 0].shape[0]
        breakevens = df[df["pnl"] == 0].shape[0]
        total = len(df)

        win_rate = (wins / total) * 100 if total > 0 else 0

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

        # R-multiples using INITIAL risk (not moved SL)
        r_mults = []
        for t in trades:
            risk_per_unit = float(t.get("risk_per_unit", 0.0))
            if risk_per_unit > 0:
                risk = risk_per_unit * float(t["qty"])
                r_mults.append(float(t["pnl"]) / risk)

        avg_r = float(np.mean(r_mults)) if r_mults else 0.0

        print(f"\n=== {self.market} Backtest Report ===")
        print(f"Total trades: {total}")
        print(f"Wins: {wins} | Losses: {losses} | Breakevens: {breakevens}")
        print(f"Win rate: {win_rate:.2f}%")
        print(f"Initial balance: ${self.initial_balance:,.2f}")
        print(f"Final balance:   ${final_balance:,.2f}")
        print(f"Total profit:    ${total_profit:,.2f}")
        print(f"ROI: {roi:.2f}%")
        print(f"Max drawdown (USDT): {max_dd:,.2f}")
        print(f"Max drawdown (% of peak): {max_dd_pct:.2f}%")
        print(f"Annualized Sharpe: {sharpe:.2f}" if sharpe is not None else "Annualized Sharpe: N/A")
        print(f"Average R-multiple: {avg_r:.2f}")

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

    def _close_trade(self, trade, exit_price, df, i):
        # Exit action depends on side: long exit = SELL, short exit = BUY
        exec_exit = self._apply_slippage(exit_price, side=trade["side"], is_entry=False)

        if trade["side"] == "long":
            gross_pnl = (exec_exit - trade["entry"]) * trade["qty"]
        else:
            gross_pnl = (trade["entry"] - exec_exit) * trade["qty"]

        exit_fee = self._calc_fee(exec_exit, trade["qty"])

        # Balance already paid entry_fee on entry; add (gross - exit_fee) now
        self.balance += (gross_pnl - exit_fee)

        net_pnl = (gross_pnl - exit_fee) - float(trade.get("entry_fee", 0.0))

        trade["exit_price"] = exec_exit
        trade["exit_time"] = df.index[i]
        trade["gross_pnl"] = gross_pnl
        trade["exit_fee"] = exit_fee
        trade["pnl"] = net_pnl
        trade["result"] = "win" if net_pnl > 0 else "loss" if net_pnl < 0 else "breakeven"

        self.trades.append(trade)
        if self.portfolio:
            self.portfolio.release(self.symbol)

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

    # ------------------------- Stop Management -------------------------

    def _move_sl_best_practice(
        self,
        side: str,
        entry: float,
        sl_initial: float,
        sl_current: float,
        bar_high: float,
        bar_low: float,
        r_trigger_be: float = 1.0,     # breakeven at +1R
        r_trigger_trail: float = 2.0,  # start trailing at +2R
        be_buffer: float = 0.0,
    ) -> float:
        """
        Candle-safe stop management using high/low.
        Conservative: this is applied only after confirming no TP/SL hit this bar.
        - Moves SL to breakeven at +1R
        - Optionally trails after +2R (locks ~1R behind extreme)
        """
        risk = abs(entry - sl_initial)
        if risk <= 0:
            return sl_current

        if side == "long":
            be_trigger = entry + r_trigger_be * risk
            trail_trigger = entry + r_trigger_trail * risk

            if bar_high >= be_trigger:
                sl_current = max(sl_current, entry + be_buffer)

            if bar_high >= trail_trigger:
                trail_sl = bar_high - risk
                sl_current = max(sl_current, trail_sl)

            return sl_current

        # short
        be_trigger = entry - r_trigger_be * risk
        trail_trigger = entry - r_trigger_trail * risk

        if bar_low <= be_trigger:
            sl_current = min(sl_current, entry - be_buffer)

        if bar_low <= trail_trigger:
            trail_sl = bar_low + risk
            sl_current = min(sl_current, trail_sl)

        return sl_current

    # ------------------------- Export -------------------------

    def _save_to_json(self, filepath: str):
        with open(filepath, "w") as f:
            yaml.dump({"trades": self.trades}, f)
