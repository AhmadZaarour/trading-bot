# XRPUSDT hourly strategy comparison

Training ends before 2024-11-01. Validation ends before 2025-07-01. The holdout begins on that date. Each period starts flat with 1,000 USDT.

Cells show net return / maximum drawdown / closed trades. The last column repeats the holdout at twice the fees and slippage.

The selection maximizes the lower of the training and validation return-to-drawdown ratios, with a 1% drawdown floor. A profile needs at least 30 training and 10 validation trades. Ranking does not imply profitability.

## Futures

Baseline `simple` · Selected `adaptive_70`

| Profile | Training | Validation | Holdout | Double costs |
|---|---:|---:|---:|---:|
| `simple` | -59.73% / 65.97% / 374 | +30.45% / 21.74% / 156 | -41.41% / 44.01% / 115 | -55.77% / 56.92% / 115 |
| `simple_corrected` | -91.90% / 92.12% / 787 | -23.08% / 39.81% / 314 | — | — |
| `adaptive_60` | -16.11% / 22.21% / 120 | +32.33% / 6.84% / 53 | — | — |
| `adaptive_70` | -9.45% / 16.50% / 75 | +39.62% / 4.57% / 34 | +0.30% / 11.82% / 30 | -4.47% / 13.65% / 30 |
| `adaptive_80` | -8.70% / 14.16% / 42 | +17.29% / 3.63% / 18 | — | — |

## Spot

Baseline `volume_12` · Selected `volume_18`

| Profile | Training | Validation | Holdout | Double costs |
|---|---:|---:|---:|---:|
| `volume_12` | -19.50% / 29.20% / 70 | +38.23% / 6.29% / 33 | +10.00% / 13.74% / 28 | +4.97% / 14.89% / 28 |
| `volume_10` | -14.47% / 26.35% / 80 | +29.73% / 7.09% / 41 | — | — |
| `volume_15` | -9.92% / 21.70% / 52 | +24.63% / 6.86% / 30 | — | — |
| `volume_18` | -6.84% / 19.07% / 44 | +20.06% / 5.94% / 21 | +0.65% / 16.33% / 21 | -2.87% / 17.57% / 21 |

The holdout was excluded from profile selection. Aggregate results for the full history were previously viewed, so this is a retrospective comparison. The spot file has one missing hour. See the README for model assumptions and limitations.
