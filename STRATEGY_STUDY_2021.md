# Strategy study · 2h candles

Independent 1,000 USDT accounts for BTCUSDT, ETHUSDT, XRPUSDT, SOLUSDT, BNBUSDT. Fee 0.040% and slippage 5 bps per fill.
Training starts 2021-01-01. Validation begins 2021-05-01. Holdout begins 2021-09-01 and ends before 2022-01-01. Each window starts flat. Double costs repeats the holdout with twice the fees and slippage.

Returns are equal-weight means across independent pairs. Drawdown is the worst single-pair holdout drawdown. Trades are summed. All rules were fixed before evaluation. Comparing many combinations can produce chance winners.

Entries use completed candles and fill at the next open. Spot allows longs only. The ATR reference uses a stop 1.5 ATR away and a target at twice the initial risk. No profile or trading preference is changed.

## Futures

### Holdout returns by pair · `atr` exit

| Entry | BTCUSDT | ETHUSDT | XRPUSDT | SOLUSDT | BNBUSDT |
|---|---:|---:|---:|---:|---:|
| trend_following | -0.85% | -20.39% | -9.62% | +5.47% | -5.22% |
| breakout | -9.24% | -21.43% | -15.17% | +11.66% | -18.91% |
| mean_reversion | -1.74% | +3.36% | +1.61% | +0.00% | +1.44% |
| momentum | -13.21% | -21.92% | -19.08% | +5.06% | -15.95% |
| multi_timeframe | -13.35% | -10.12% | -8.30% | -14.70% | -4.88% |

### Entry and exit comparison

| Entry | Exit | Training | Validation | Holdout | Double costs | Worst drawdown | Profitable pairs | Trades |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| trend_following | fixed_rr | -16.04% | -0.64% | -17.81% | -21.66% | 32.11% | 0/5 | 145 |
| trend_following | atr | -1.33% | +10.41% | -6.12% | -8.45% | 22.61% | 1/5 | 113 |
| trend_following | trailing | +1.27% | +10.30% | -5.79% | -7.83% | 15.39% | 1/5 | 122 |
| trend_following | break_even | +0.86% | +11.70% | -5.92% | -8.46% | 21.31% | 2/5 | 114 |
| trend_following | partial | -1.11% | +6.63% | -5.35% | -7.50% | 19.23% | 1/5 | 113 |
| trend_following | dynamic | +1.05% | +10.34% | -6.06% | -8.56% | 22.88% | 1/5 | 151 |
| breakout | fixed_rr | -37.50% | -41.53% | -25.55% | -35.26% | 43.22% | 0/5 | 350 |
| breakout | atr | +8.37% | +6.94% | -10.62% | -14.81% | 26.21% | 1/5 | 275 |
| breakout | trailing | -1.91% | -3.72% | -6.35% | -11.48% | 16.51% | 0/5 | 289 |
| breakout | break_even | +7.09% | +2.31% | -11.97% | -15.48% | 22.83% | 1/5 | 276 |
| breakout | partial | +6.29% | +6.48% | -11.33% | -15.10% | 24.14% | 1/5 | 275 |
| breakout | dynamic | +9.12% | +6.78% | -9.19% | -13.21% | 24.58% | 1/5 | 275 |
| mean_reversion | fixed_rr | -1.23% | -1.45% | -0.84% | -0.96% | 3.63% | 1/5 | 5 |
| mean_reversion | atr | -0.84% | -0.41% | +0.93% | +0.73% | 2.77% | 3/5 | 5 |
| mean_reversion | trailing | -0.78% | -1.21% | +0.91% | +0.44% | 2.77% | 3/5 | 5 |
| mean_reversion | break_even | -0.15% | -0.41% | +0.60% | +0.41% | 2.77% | 2/5 | 5 |
| mean_reversion | partial | -0.29% | -0.58% | +0.60% | +0.45% | 2.77% | 3/5 | 5 |
| mean_reversion | dynamic | -0.35% | -0.44% | -0.48% | -0.57% | 2.84% | 1/5 | 5 |
| momentum | fixed_rr | -33.73% | -30.47% | -31.96% | -40.87% | 47.53% | 0/5 | 393 |
| momentum | atr | +13.22% | +16.56% | -13.02% | -16.94% | 30.30% | 1/5 | 309 |
| momentum | trailing | +2.36% | -1.17% | -4.14% | -10.52% | 21.21% | 2/5 | 339 |
| momentum | break_even | +4.27% | +4.97% | -9.03% | -12.91% | 24.32% | 1/5 | 312 |
| momentum | partial | +8.67% | +11.60% | -9.61% | -13.92% | 24.00% | 1/5 | 309 |
| momentum | dynamic | +10.03% | +8.55% | -10.05% | -14.71% | 32.65% | 1/5 | 316 |
| multi_timeframe | fixed_rr | -51.36% | -48.43% | -33.17% | -42.92% | 51.87% | 0/5 | 425 |
| multi_timeframe | atr | +24.43% | +7.47% | -10.27% | -15.34% | 22.64% | 0/5 | 260 |
| multi_timeframe | trailing | +8.35% | -4.25% | -5.83% | -11.01% | 19.44% | 1/5 | 292 |
| multi_timeframe | break_even | +11.80% | -0.58% | -13.74% | -17.42% | 23.41% | 0/5 | 267 |
| multi_timeframe | partial | +14.72% | +4.77% | -9.91% | -14.58% | 18.82% | 0/5 | 260 |
| multi_timeframe | dynamic | +23.86% | +8.89% | -13.21% | -17.78% | 23.26% | 0/5 | 269 |

### Holdout trade analytics

Profit factor pools positive and negative net trades across pairs. Expectancy is mean net profit in units of the initial stop risk. MAE and MFE are mean excursions in those same units.

| Entry | Exit | Trades | Win rate | Profit factor | Expectancy | MAE | MFE |
|---|---|---:|---:|---:|---:|---:|---:|
| trend_following | fixed_rr | 145 | 24.1% | 0.51 | -0.413 | 0.849 | 0.835 |
| trend_following | atr | 113 | 35.4% | 0.75 | -0.158 | 0.787 | 0.925 |
| trend_following | trailing | 122 | 36.9% | 0.67 | -0.138 | 0.537 | 0.786 |
| trend_following | break_even | 114 | 29.8% | 0.72 | -0.150 | 0.711 | 0.896 |
| trend_following | partial | 113 | 42.5% | 0.75 | -0.134 | 0.787 | 0.925 |
| trend_following | dynamic | 151 | 23.8% | 0.69 | -0.124 | 0.530 | 0.650 |
| breakout | fixed_rr | 350 | 29.1% | 0.66 | -0.255 | 0.786 | 0.818 |
| breakout | atr | 275 | 34.5% | 0.81 | -0.112 | 0.771 | 0.991 |
| breakout | trailing | 289 | 29.8% | 0.84 | -0.058 | 0.510 | 0.844 |
| breakout | break_even | 276 | 25.4% | 0.76 | -0.124 | 0.700 | 0.968 |
| breakout | partial | 275 | 38.9% | 0.77 | -0.121 | 0.771 | 0.991 |
| breakout | dynamic | 275 | 32.4% | 0.83 | -0.096 | 0.736 | 0.985 |
| mean_reversion | fixed_rr | 5 | 20.0% | 0.42 | -0.526 | 0.810 | 0.564 |
| mean_reversion | atr | 5 | 60.0% | 2.31 | 0.535 | 0.730 | 1.181 |
| mean_reversion | trailing | 5 | 60.0% | 2.49 | 0.528 | 0.630 | 1.181 |
| mean_reversion | break_even | 5 | 40.0% | 1.82 | 0.343 | 0.691 | 1.181 |
| mean_reversion | partial | 5 | 60.0% | 1.84 | 0.340 | 0.730 | 1.181 |
| mean_reversion | dynamic | 5 | 20.0% | 0.20 | -0.285 | 0.437 | 0.178 |
| momentum | fixed_rr | 393 | 28.0% | 0.62 | -0.290 | 0.810 | 0.832 |
| momentum | atr | 309 | 34.0% | 0.80 | -0.122 | 0.793 | 1.022 |
| momentum | trailing | 339 | 33.3% | 0.91 | -0.032 | 0.509 | 0.868 |
| momentum | break_even | 312 | 26.6% | 0.84 | -0.079 | 0.692 | 0.998 |
| momentum | partial | 309 | 38.5% | 0.82 | -0.090 | 0.793 | 1.022 |
| momentum | dynamic | 316 | 30.1% | 0.83 | -0.092 | 0.729 | 0.998 |
| multi_timeframe | fixed_rr | 425 | 27.8% | 0.63 | -0.297 | 0.814 | 0.793 |
| multi_timeframe | atr | 260 | 35.4% | 0.81 | -0.106 | 0.785 | 1.001 |
| multi_timeframe | trailing | 292 | 31.8% | 0.86 | -0.053 | 0.515 | 0.851 |
| multi_timeframe | break_even | 267 | 23.6% | 0.72 | -0.147 | 0.708 | 0.972 |
| multi_timeframe | partial | 260 | 38.8% | 0.79 | -0.108 | 0.785 | 1.001 |
| multi_timeframe | dynamic | 269 | 28.3% | 0.74 | -0.141 | 0.724 | 0.948 |
