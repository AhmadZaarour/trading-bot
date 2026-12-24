# Strategy study · 2h candles

Independent 1,000 USDT accounts for BTCUSDT, ETHUSDT, XRPUSDT, SOLUSDT, BNBUSDT. Fee 0.040% and slippage 5 bps per fill.
Training starts 2022-01-01. Validation begins 2022-05-01. Holdout begins 2022-09-01 and ends before 2023-01-01. Each window starts flat. Double costs repeats the holdout with twice the fees and slippage.

Returns are equal-weight means across independent pairs. Drawdown is the worst single-pair holdout drawdown. Trades are summed. All rules were fixed before evaluation. Comparing many combinations can produce chance winners.

Entries use completed candles and fill at the next open. Spot allows longs only. The ATR reference uses a stop 1.5 ATR away and a target at twice the initial risk. No profile or trading preference is changed.

## Futures

### Holdout returns by pair · `atr` exit

| Entry | BTCUSDT | ETHUSDT | XRPUSDT | SOLUSDT | BNBUSDT |
|---|---:|---:|---:|---:|---:|
| trend_following | -8.58% | -2.52% | -6.29% | +10.81% | -7.92% |
| breakout | -4.67% | -18.59% | -6.99% | -5.24% | -15.21% |
| mean_reversion | +0.69% | +3.39% | +0.00% | +3.41% | +0.00% |
| momentum | -11.87% | -6.61% | -9.38% | -4.05% | -19.65% |
| multi_timeframe | -24.71% | -27.09% | -9.55% | +16.43% | -5.37% |

### Entry and exit comparison

| Entry | Exit | Training | Validation | Holdout | Double costs | Worst drawdown | Profitable pairs | Trades |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| trend_following | fixed_rr | -6.61% | -19.60% | -6.42% | -12.00% | 21.03% | 1/5 | 120 |
| trend_following | atr | +4.85% | -7.36% | -2.90% | -5.25% | 12.65% | 1/5 | 100 |
| trend_following | trailing | +2.24% | -9.29% | -1.93% | -4.94% | 10.98% | 1/5 | 114 |
| trend_following | break_even | +4.00% | -8.68% | -3.42% | -6.57% | 12.65% | 1/5 | 102 |
| trend_following | partial | +1.64% | -7.62% | -4.77% | -7.26% | 13.36% | 1/5 | 100 |
| trend_following | dynamic | +1.35% | -9.60% | -0.38% | -4.24% | 10.98% | 2/5 | 141 |
| breakout | fixed_rr | +1.35% | -3.35% | -17.30% | -26.11% | 36.99% | 1/5 | 292 |
| breakout | atr | +7.05% | +19.33% | -10.14% | -16.02% | 21.47% | 0/5 | 251 |
| breakout | trailing | +2.38% | -0.55% | -12.89% | -18.88% | 26.45% | 0/5 | 265 |
| breakout | break_even | +4.83% | +12.91% | -7.80% | -14.61% | 21.22% | 1/5 | 253 |
| breakout | partial | +5.31% | +17.23% | -7.41% | -14.46% | 19.87% | 0/5 | 251 |
| breakout | dynamic | +6.66% | +15.41% | -8.81% | -15.21% | 20.23% | 0/5 | 251 |
| mean_reversion | fixed_rr | -1.10% | -0.37% | +0.46% | +0.26% | 2.66% | 2/5 | 4 |
| mean_reversion | atr | -0.43% | +0.65% | +1.50% | +1.30% | 2.26% | 3/5 | 4 |
| mean_reversion | trailing | -0.75% | -0.23% | +0.66% | +0.47% | 1.54% | 3/5 | 4 |
| mean_reversion | break_even | -0.09% | -0.03% | +0.80% | +0.63% | 2.29% | 2/5 | 4 |
| mean_reversion | partial | -0.08% | +0.48% | +1.01% | +0.84% | 2.26% | 2/5 | 4 |
| mean_reversion | dynamic | -0.07% | -0.09% | +0.12% | -0.05% | 0.29% | 2/5 | 4 |
| momentum | fixed_rr | -4.82% | -24.11% | -20.80% | -28.89% | 34.57% | 0/5 | 303 |
| momentum | atr | -0.90% | +10.08% | -10.31% | -16.52% | 23.37% | 0/5 | 257 |
| momentum | trailing | +2.09% | -4.25% | -8.61% | -15.21% | 19.37% | 0/5 | 283 |
| momentum | break_even | +0.36% | +9.21% | -5.71% | -12.17% | 18.49% | 1/5 | 260 |
| momentum | partial | -0.16% | +8.21% | -7.12% | -13.91% | 17.57% | 0/5 | 257 |
| momentum | dynamic | +5.47% | +7.68% | -7.67% | -14.62% | 24.03% | 0/5 | 261 |
| multi_timeframe | fixed_rr | -21.30% | -19.80% | -27.85% | -35.82% | 31.45% | 0/5 | 301 |
| multi_timeframe | atr | +8.76% | +6.02% | -10.06% | -15.25% | 27.09% | 1/5 | 221 |
| multi_timeframe | trailing | +1.22% | -4.65% | -12.84% | -18.42% | 21.83% | 0/5 | 238 |
| multi_timeframe | break_even | +5.00% | +2.97% | -10.96% | -16.10% | 27.10% | 1/5 | 225 |
| multi_timeframe | partial | +6.89% | +4.50% | -8.41% | -13.69% | 25.29% | 1/5 | 221 |
| multi_timeframe | dynamic | +2.76% | +5.44% | -8.82% | -14.94% | 22.33% | 1/5 | 228 |

### Holdout trade analytics

Profit factor pools positive and negative net trades across pairs. Expectancy is mean net profit in units of the initial stop risk. MAE and MFE are mean excursions in those same units.

| Entry | Exit | Trades | Win rate | Profit factor | Expectancy | MAE | MFE |
|---|---|---:|---:|---:|---:|---:|---:|
| trend_following | fixed_rr | 120 | 32.5% | 0.77 | -0.160 | 0.814 | 0.818 |
| trend_following | atr | 100 | 36.0% | 0.87 | -0.079 | 0.792 | 0.940 |
| trend_following | trailing | 114 | 33.3% | 0.89 | -0.047 | 0.556 | 0.815 |
| trend_following | break_even | 102 | 31.4% | 0.83 | -0.090 | 0.742 | 0.916 |
| trend_following | partial | 100 | 39.0% | 0.75 | -0.140 | 0.792 | 0.940 |
| trend_following | dynamic | 141 | 23.4% | 0.98 | -0.012 | 0.476 | 0.666 |
| breakout | fixed_rr | 292 | 31.5% | 0.74 | -0.208 | 0.807 | 0.882 |
| breakout | atr | 251 | 35.1% | 0.81 | -0.113 | 0.780 | 1.014 |
| breakout | trailing | 265 | 31.3% | 0.67 | -0.147 | 0.545 | 0.816 |
| breakout | break_even | 253 | 26.5% | 0.82 | -0.085 | 0.689 | 0.977 |
| breakout | partial | 251 | 38.2% | 0.83 | -0.083 | 0.780 | 1.014 |
| breakout | dynamic | 251 | 33.1% | 0.83 | -0.096 | 0.758 | 1.013 |
| mean_reversion | fixed_rr | 4 | 50.0% | 1.62 | 0.357 | 0.743 | 1.350 |
| mean_reversion | atr | 4 | 75.0% | 5.12 | 1.143 | 0.564 | 1.589 |
| mean_reversion | trailing | 4 | 75.0% | 4.00 | 0.545 | 0.455 | 1.323 |
| mean_reversion | break_even | 4 | 50.0% | 3.10 | 0.644 | 0.564 | 1.482 |
| mean_reversion | partial | 4 | 75.0% | 3.78 | 0.770 | 0.564 | 1.589 |
| mean_reversion | dynamic | 4 | 50.0% | 3.12 | 0.082 | 0.132 | 0.355 |
| momentum | fixed_rr | 303 | 30.7% | 0.70 | -0.228 | 0.809 | 0.871 |
| momentum | atr | 257 | 35.0% | 0.80 | -0.111 | 0.780 | 1.027 |
| momentum | trailing | 283 | 35.7% | 0.78 | -0.088 | 0.532 | 0.851 |
| momentum | break_even | 260 | 28.5% | 0.87 | -0.053 | 0.697 | 1.003 |
| momentum | partial | 257 | 40.1% | 0.84 | -0.075 | 0.780 | 1.027 |
| momentum | dynamic | 261 | 31.8% | 0.84 | -0.078 | 0.727 | 1.018 |
| multi_timeframe | fixed_rr | 301 | 26.9% | 0.59 | -0.320 | 0.823 | 0.768 |
| multi_timeframe | atr | 221 | 33.0% | 0.78 | -0.147 | 0.783 | 0.990 |
| multi_timeframe | trailing | 238 | 30.7% | 0.63 | -0.164 | 0.549 | 0.800 |
| multi_timeframe | break_even | 225 | 24.0% | 0.71 | -0.154 | 0.698 | 0.944 |
| multi_timeframe | partial | 221 | 36.2% | 0.77 | -0.123 | 0.783 | 0.990 |
| multi_timeframe | dynamic | 228 | 30.7% | 0.80 | -0.115 | 0.731 | 0.952 |

## Spot

### Holdout returns by pair · `atr` exit

| Entry | BTCUSDT | ETHUSDT | XRPUSDT | SOLUSDT | BNBUSDT |
|---|---:|---:|---:|---:|---:|
| trend_following | -3.36% | -8.16% | -1.31% | +9.77% | -0.87% |
| breakout | -5.14% | -6.05% | +0.54% | -12.30% | -8.28% |
| mean_reversion | -1.21% | +3.90% | +0.00% | +3.85% | +0.00% |
| momentum | -2.60% | -5.21% | -6.70% | -12.54% | -0.95% |
| multi_timeframe | -8.23% | -9.14% | +4.91% | -6.73% | -14.74% |

### Entry and exit comparison

| Entry | Exit | Training | Validation | Holdout | Double costs | Worst drawdown | Profitable pairs | Trades |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| trend_following | fixed_rr | -5.45% | +0.14% | -3.95% | -5.03% | 10.81% | 0/5 | 44 |
| trend_following | atr | -0.40% | +3.71% | -0.79% | -1.95% | 8.16% | 1/5 | 34 |
| trend_following | trailing | -3.56% | +2.46% | -0.67% | -1.91% | 6.92% | 2/5 | 42 |
| trend_following | break_even | -1.39% | +1.41% | -2.42% | -3.59% | 8.16% | 2/5 | 37 |
| trend_following | partial | -1.99% | +1.87% | -1.76% | -2.88% | 9.04% | 1/5 | 34 |
| trend_following | dynamic | -4.21% | +2.55% | +0.96% | -1.50% | 6.67% | 3/5 | 47 |
| breakout | fixed_rr | -4.27% | +2.11% | -6.29% | -10.30% | 13.04% | 0/5 | 122 |
| breakout | atr | -0.63% | +4.32% | -6.25% | -9.74% | 15.84% | 1/5 | 106 |
| breakout | trailing | -3.59% | -1.16% | -7.24% | -11.70% | 16.05% | 0/5 | 110 |
| breakout | break_even | -4.04% | -0.16% | -6.27% | -10.13% | 17.52% | 0/5 | 107 |
| breakout | partial | -2.46% | +4.53% | -4.27% | -7.70% | 12.61% | 0/5 | 106 |
| breakout | dynamic | -0.97% | +1.34% | -6.13% | -9.70% | 15.82% | 1/5 | 107 |
| mean_reversion | fixed_rr | -0.23% | +0.00% | +0.06% | -0.07% | 1.63% | 1/5 | 5 |
| mean_reversion | atr | -0.42% | +0.00% | +1.31% | +1.20% | 2.52% | 2/5 | 5 |
| mean_reversion | trailing | -0.42% | +0.00% | +0.31% | +0.16% | 1.52% | 2/5 | 5 |
| mean_reversion | break_even | -0.42% | +0.00% | +0.52% | +0.40% | 2.64% | 1/5 | 5 |
| mean_reversion | partial | -0.42% | +0.00% | +0.85% | +0.74% | 1.76% | 2/5 | 5 |
| mean_reversion | dynamic | -0.42% | +0.00% | +0.11% | -0.05% | 0.48% | 2/5 | 5 |
| momentum | fixed_rr | -5.84% | -4.58% | -5.23% | -10.22% | 12.84% | 1/5 | 138 |
| momentum | atr | -7.88% | +3.20% | -5.60% | -9.10% | 22.44% | 0/5 | 120 |
| momentum | trailing | -7.85% | +1.42% | -2.86% | -6.78% | 19.11% | 1/5 | 129 |
| momentum | break_even | -8.98% | +3.89% | -3.35% | -6.62% | 21.17% | 2/5 | 122 |
| momentum | partial | -6.61% | +3.93% | -4.72% | -8.29% | 19.46% | 1/5 | 120 |
| momentum | dynamic | -5.90% | +2.30% | -5.10% | -8.76% | 23.15% | 0/5 | 122 |
| multi_timeframe | fixed_rr | -7.51% | -0.90% | -5.89% | -8.67% | 11.83% | 1/5 | 90 |
| multi_timeframe | atr | -4.21% | -1.78% | -6.79% | -8.94% | 14.74% | 1/5 | 68 |
| multi_timeframe | trailing | -5.64% | -3.55% | -6.77% | -9.45% | 13.70% | 0/5 | 75 |
| multi_timeframe | break_even | -3.97% | -6.21% | -6.67% | -9.45% | 15.92% | 1/5 | 70 |
| multi_timeframe | partial | -3.98% | -1.67% | -4.44% | -6.66% | 11.84% | 2/5 | 68 |
| multi_timeframe | dynamic | -5.59% | -2.50% | -5.21% | -7.34% | 15.09% | 1/5 | 68 |

### Holdout trade analytics

Profit factor pools positive and negative net trades across pairs. Expectancy is mean net profit in units of the initial stop risk. MAE and MFE are mean excursions in those same units.

| Entry | Exit | Trades | Win rate | Profit factor | Expectancy | MAE | MFE |
|---|---|---:|---:|---:|---:|---:|---:|
| trend_following | fixed_rr | 44 | 22.7% | 0.48 | -0.452 | 0.879 | 0.651 |
| trend_following | atr | 34 | 32.4% | 0.90 | -0.102 | 0.800 | 1.003 |
| trend_following | trailing | 42 | 31.0% | 0.91 | -0.065 | 0.577 | 0.801 |
| trend_following | break_even | 37 | 24.3% | 0.72 | -0.199 | 0.775 | 0.937 |
| trend_following | partial | 34 | 38.2% | 0.77 | -0.169 | 0.800 | 1.003 |
| trend_following | dynamic | 47 | 27.7% | 1.15 | 0.018 | 0.559 | 0.743 |
| breakout | fixed_rr | 122 | 29.5% | 0.67 | -0.257 | 0.806 | 0.806 |
| breakout | atr | 106 | 33.0% | 0.73 | -0.162 | 0.777 | 0.974 |
| breakout | trailing | 110 | 29.1% | 0.59 | -0.172 | 0.574 | 0.789 |
| breakout | break_even | 107 | 21.5% | 0.68 | -0.158 | 0.685 | 0.923 |
| breakout | partial | 106 | 37.7% | 0.77 | -0.115 | 0.777 | 0.974 |
| breakout | dynamic | 107 | 29.9% | 0.72 | -0.158 | 0.745 | 0.971 |
| mean_reversion | fixed_rr | 5 | 40.0% | 1.09 | 0.060 | 0.795 | 1.067 |
| mean_reversion | atr | 5 | 60.0% | 3.90 | 0.673 | 0.654 | 1.261 |
| mean_reversion | trailing | 5 | 60.0% | 1.90 | 0.209 | 0.566 | 1.062 |
| mean_reversion | break_even | 5 | 40.0% | 2.10 | 0.278 | 0.654 | 1.182 |
| mean_reversion | partial | 5 | 60.0% | 2.90 | 0.376 | 0.654 | 1.261 |
| mean_reversion | dynamic | 5 | 40.0% | 2.11 | -0.019 | 0.182 | 0.287 |
| momentum | fixed_rr | 138 | 31.9% | 0.75 | -0.187 | 0.786 | 0.905 |
| momentum | atr | 120 | 35.0% | 0.79 | -0.108 | 0.773 | 0.973 |
| momentum | trailing | 129 | 34.9% | 0.85 | -0.060 | 0.535 | 0.846 |
| momentum | break_even | 122 | 27.9% | 0.85 | -0.049 | 0.684 | 0.964 |
| momentum | partial | 120 | 39.2% | 0.79 | -0.100 | 0.773 | 0.973 |
| momentum | dynamic | 122 | 32.0% | 0.80 | -0.094 | 0.735 | 0.972 |
| multi_timeframe | fixed_rr | 90 | 26.7% | 0.60 | -0.334 | 0.813 | 0.724 |
| multi_timeframe | atr | 68 | 27.9% | 0.58 | -0.293 | 0.787 | 0.920 |
| multi_timeframe | trailing | 75 | 26.7% | 0.47 | -0.246 | 0.569 | 0.742 |
| multi_timeframe | break_even | 70 | 17.1% | 0.50 | -0.273 | 0.690 | 0.858 |
| multi_timeframe | partial | 68 | 30.9% | 0.64 | -0.209 | 0.787 | 0.920 |
| multi_timeframe | dynamic | 68 | 27.9% | 0.64 | -0.222 | 0.723 | 0.920 |
