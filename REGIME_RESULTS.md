# Offline strategy selection · XRPUSDT hourly candles

Training starts after warmup. Validation starts 2024-11-01. The holdout starts 2025-07-01 and ends at the last closed bar. Each period begins flat with 1,000 USDT. Each fill costs 0.040% in fees and 5 bps of slippage. The stress test doubles both costs without reselecting profiles.

The baseline uses the original profile. The fixed selection uses the strategy comparison's training and validation ranking. The regime selector decides only when flat and can skip entries. An idle cash balance earns 0% in this simulation.

## Selection rules

- A volatile bar has ATR divided by close at least 1.5 times its median over the preceding 168 bars. This rule takes priority.
- Otherwise ADX of at least 25 and the direction of EMA 20 relative to EMA 50 determine uptrend or downtrend. Other bars are classified as range.
- Each filled trade is attributed to conditions at the prior signal close. The score is the lower mean net return per trade across training and validation, measured against the account balance before each trade.
- Require at least 10 training and 5 validation trades per regime and a positive score. If no profile qualifies, skip that regime.

## Futures

| Policy | Holdout return | Drawdown | Trades | Double cost return | Drawdown | Trades |
|---|---:|---:|---:|---:|---:|---:|
| Baseline · `simple` | -41.41% | 44.01% | 115 | -55.77% | 56.92% | 115 |
| Fixed selection · `adaptive_70` | +0.30% | 11.82% | 30 | -4.47% | 13.65% | 30 |
| By regime | +0.00% | 0.00% | 0 | +0.00% | 0.00% | 0 |

The candidate columns show the best score among profiles meeting the trade counts, including rejected candidates. A dash means no profile met both counts.

| Regime | Best candidate | Training mean (trades) | Validation mean (trades) | Decision | Holdout trades |
|---|---|---:|---:|---|---:|
| Volatile | `adaptive_60` | -0.339% (17) | -0.148% (6) | Skip | 0 |
| Uptrend | `adaptive_70` | -0.022% (31) | +0.712% (24) | Skip | 0 |
| Downtrend | `simple_corrected` | -0.130% (181) | +0.014% (44) | Skip | 0 |
| Range | `simple` | -0.193% (216) | +0.058% (90) | Skip | 0 |

## Spot

| Policy | Holdout return | Drawdown | Trades | Double cost return | Drawdown | Trades |
|---|---:|---:|---:|---:|---:|---:|
| Baseline · `volume_12` | +10.00% | 13.74% | 28 | +4.97% | 14.89% | 28 |
| Fixed selection · `volume_18` | +0.65% | 16.33% | 21 | -2.87% | 17.57% | 21 |
| By regime | -7.56% | 7.66% | 4 | -8.10% | 8.12% | 4 |

The candidate columns show the best score among profiles meeting the trade counts, including rejected candidates. A dash means no profile met both counts.

| Regime | Best candidate | Training mean (trades) | Validation mean (trades) | Decision | Holdout trades |
|---|---|---:|---:|---|---:|
| Volatile | `volume_18` | -0.385% (10) | +0.430% (5) | Skip | 0 |
| Uptrend | `volume_10` | -0.107% (45) | +0.603% (23) | Skip | 0 |
| Downtrend | — | — | — | Skip | 0 |
| Range | `volume_10` | +0.199% (15) | +1.224% (8) | Use | 4 |

## Interpretation limits

This is a retrospective study of one pair. Earlier analyses saw aggregate results for these dates. The holdout was excluded from fitting, but repeated evaluation can still bias conclusions. Sparse trades, changing costs and the missing spot candle limit generalization. Regime counts depend on which earlier trades occupied the position. No policy is promoted to testnet.
