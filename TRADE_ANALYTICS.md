# What drove the five-pair portfolio results?

**Execution costs account for 72% of the futures loss on the recorded fills.**
Even a separate simulation with free execution lost 30.82%. The first questions
to test are whether the futures entries justify their trading costs and why
volatile signals perform so poorly. Reducing position size alone left the
average trade unprofitable.

## Same settings and candles as the first portfolio runs

| Metric | Futures · `simple` | Spot · `volume_12` |
|---|---:|---:|
| Closed trades | 714 | 140 |
| Net return | −85.52% | +2.41% |
| Maximum drawdown | 86.05% | 23.91% |
| Profit factor after costs | 0.752 | 1.019 |
| Expectancy per trade | −1.20 USDT | +0.17 USDT |
| Expectancy in initial risk units | −0.184 R | +0.011 R |
| Win rate | 28.57% | 39.29% |
| Break-even win rate at observed average win and loss | 34.73% | 38.84% |
| Longest losing streak | 21 | 9 |
| Mean adverse excursion | 0.83 R | 0.73 R |
| Mean favorable excursion | 1.14 R | 1.01 R |

Each account started with 1,000 USDT. The simulation covered 6,127 shared
four-hour candles from March 5, 2024 at 20:00 UTC through December 21, 2026
at 20:00 UTC after indicator warmup and lookback. All original trade fields
and both equity curves matched the earlier runs. Each R measures the initial
distance to the stop times the filled quantity, before fees.

## Costs and sizing

| P&L component in USDT | Futures | Spot |
|---|---:|---:|
| Price movement at quoted prices | −239.09 | +158.55 |
| Slippage | −342.30 | −74.72 |
| Fees | −273.84 | −59.77 |
| Net | **−855.23** | **+24.06** |

The table holds the fills and quantities fixed. Futures longs earned 49.70 USDT
at quoted prices but lost 321.51 after costs. Shorts lost 288.80 before costs
and 533.72 after costs. Longs had worse mean net returns in risk units
(−0.204 R versus −0.157 R). Comparing dollar losses alone obscures the effect
of different position sizes and capital available at each entry.

Changing the assumptions and rerunning the simulator also changes the trades
and quantities that can fill. Each row below changes one assumption from the
corresponding baseline.

| Replay | Trades | Net return | Mean net R |
|---|---:|---:|---:|
| Futures with fees and slippage set to zero | 712 | −30.82% | −0.014 |
| Futures with risk per trade reduced from 2% to 1% | 724 | −66.35% | −0.186 |
| Spot with fees and slippage doubled | 140 | −8.89% | −0.055 |

The spot gain is sensitive to transaction costs. Its observed win rate exceeded
break-even by less than half a percentage point.

## Entries, exits and market conditions

| Futures regime at signal | Trades | Win rate | Mean net R | Net USDT |
|---|---:|---:|---:|---:|
| Volatile | 57 | 12.3% | −0.735 | −291.41 |
| Uptrend | 101 | 24.8% | −0.297 | −192.12 |
| Downtrend | 125 | 32.0% | −0.112 | −132.77 |
| Range | 431 | 30.6% | −0.106 | −238.92 |

Volatile trades accounted for 8% of futures trades and 34% of the net loss.
All four regimes lost money. Range trades earned 134.44 USDT at quoted
prices, then incurred 373.36 USDT in fees and slippage.

- **Futures exits.** The 501 stops lost 3,421.32 USDT. The 196 targets earned
  2,535.82 USDT. The 15 timeouts earned 31.58 USDT and two end-of-data
  closures lost 1.31 USDT. Timeouts contributed little to the outcome.
- **Movement before stops.** Of the 501 stopped futures trades, 290 showed
  less than 0.5 R of confirmed favorable movement, while 118 reached at least
  1 R before stopping out. For spot, 16 of 80 stops followed at least 1 R
  of favorable movement. The unknown sequence of prices inside exit candles
  makes these excursion estimates conservative.
- **Timing.** Futures lost money in every four-hour entry slot. Friday was the
  only profitable weekday in USDT, with 102 entries earning 173.90 USDT.
  Spot entries at 16:00 UTC lost 245.03 USDT across 48 trades. Entries at
  20:00 UTC earned 199.20 USDT across 24 trades. These small, overlapping
  historical groups are weak evidence for a time filter.

The next useful experiment would compare the unchanged futures baseline with
one change at a time, starting with avoiding volatile entries. A separate
test could examine moving protection after 1 R of favorable movement. Such
a rule could also cut off winners. Both ideas need unseen data and realistic
costs before drawing conclusions. No trading rules were changed in this study.

## Reproduce the baseline

Use the [portfolio example](README.md#portfolio-backtests) with default risk,
fees and profile settings. Use fill order BTCUSDT, ETHUSDT, XRPUSDT, SOLUSDT,
BNBUSDT. Use the managed four-hour files from December 22, 2023 through
December 21, 2026 UTC. If your files include earlier or later candles, the warmup and results
can differ.
Choose menu **11** for each market and **8** for saved reports. For the
three replays, set either both costs to zero, `RISK.RISK_PER_TRADE` to
`0.01`, or `BACKTEST.TAKER_FEE` and `BACKTEST.SLIPPAGE_BPS` to `0.0008` and
`10` respectively. These results are retrospective.
