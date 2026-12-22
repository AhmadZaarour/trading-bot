# trading-bot

Crypto trading bot with live engines and backtesting strategies.

## Run the CLI

From the repository root, run `python app/main.py`. The main menu offers these actions.

| Choice | Action |
|---|---|
| 1 | Start Binance testnet trading on futures or spot |
| 2 | Run an offline futures or spot backtest |
| 3 | Compare all strategy profiles offline and display the report |
| 4 | Select profiles and edit strategy parameters |
| 5 | Edit settings, save preferences, reset defaults or discard edits |
| 6 | Download three years of historical candles to a new CSV |
| 7 | View the current configuration |
| 8 | Reopen a locally saved experiment report |
| 9 | Research offline strategy selection by market regime |
| 0 | Exit, or go back within a submenu |

For a first offline run, choose **2 → 1 → 1** for a futures backtest or
**2 → 2 → 1** for spot. Both return to the menu. Each run shows the effective
settings and offers Start, Edit settings or Cancel before creating clients.
Testnet runs can place test orders and exit the CLI when the engine stops.

## Settings

Choose **5** to edit the interval, symbols, risk limits, engine settings,
backtest assumptions or strategy defaults. Enter USDT pairs separated by
commas. In fields marked `%`, enter `1.5` for 1.5% risk or `0.04` for a 0.04%
fee. YAML uses fractions such as `0.015` and `0.0004`. Press Enter at a value
prompt to cancel that field. Enter `all` for the full backtest candle history.

Changes apply to the current session immediately. In Settings, **7** reviews
and saves only fields edited in the menu, **8** removes saved preferences and
clears session overrides, and **9** discards unsaved menu edits. Each asks
for confirmation. You can use **4** on the main menu to select strategy
profiles and then **5 → 7** to save them. A testnet run ends the session,
so save any edits you want to keep before starting it.

The CLI and strategy comparison load `app/config/default.yaml`, then local
preferences from `app/config/user.yaml`, then any `--overrides` file. Each
layer replaces individual keys within `RISK`, `strategy` and `BACKTEST`.
A new `SYMBOL` list replaces the whole list. Settings stay fixed during a run.
Git ignores the local preferences file. Keep API credentials in environment
variables or the local `.env` file.

For example, save the following as `experiment.yaml` in the repository root.

```yaml
strategy:
  futures: adaptive_70
BACKTEST:
  INITIAL_BALANCE: 2500
```

| Command from the repository root | Effect |
|---|---|
| `python app/main.py --overrides experiment.yaml` | Open the usual menu with temporary settings. Choose option 2 for an offline futures backtest. |
| `python app/main.py --save-settings experiment.yaml` | Merge the file into local preferences and exit. |
| `python app/main.py --reset-settings` | Remove local preferences and exit. |

Saving writes only differences from the defaults and replaces the file
atomically. It rewrites YAML formatting and comments. Saved strategy and risk
settings also apply to testnet runs. Unknown keys, duplicate YAML keys, invalid
values and incompatible strategy names stop startup. The selected mode checks
symbol, interval and candle constraints before opening exchange clients.

## Offline backtests

- Futures backtests default to `SimpleStrategy` with long and short positions.
- Spot backtests default to `AdaptiveSpotStrategy` with cash-funded longs only.

Both default to 1,000 USDT and read the hourly XRPUSDT files in `app/past_data`.
The last downloaded candle is excluded because it may have been unfinished.
Indicators warm up before the configured lookback. The spot file lacks the
2023-03-24 13:00 UTC candle. The simulator warns about gaps and counts only
observed bars. It cannot reconstruct fills during the missing hour.

Signals use history through the current close. Entries fill at the next recorded
open with adverse slippage, provided the entry is still between stop and target.
The entry candle counts as bar one. A gap past an exit uses the opening price.
If both exits are touched after the open, the stop takes priority. Protective
exits take precedence over time exits. Remaining trades close on the last
simulated close. The equity curve includes starting equity and one mark per bar.

`BACKTEST.INITIAL_BALANCE` sets the starting USDT balance. `BACKTEST.LIMIT`
defaults to `null` for the entire file. A positive limit uses the most recent
closed candles and must leave room for warmup, lookback and a fill.

`BACKTEST` also sets simulated price and quantity steps,
minimum order sizes, taker fees (0.04% per fill) and slippage (5 basis points
per fill). These are assumptions. Funding, liquidation, partial fills, order
book depth and spot stop-limit nonfills are not modeled. Sharpe is annualized
from bar returns using a 365-day year and zero risk-free rate.

## Backtest windows and saved experiments

Open **5 → 5** to edit backtest settings. Enter UTC dates as `YYYY-MM-DD`.
The start includes that day's first candle and the end excludes that day.
Enter `all` to clear either boundary. The simulator applies `LIMIT` to recent
closed candles first, retains available pre-start history for indicators, and
starts each evaluation flat. The final included candle closes remaining trades.

For comparisons, set `COMPARISON_MARKET` to `both`, `futures` or `spot`.
Training must precede validation, which must precede the holdout. Allow enough
history in all three periods for indicator warmup and the requested lookback.
These settings illustrate a complete study window.

```yaml
BACKTEST:
  START: "2023-03-01"
  VALIDATION_START: "2024-11-01"
  HOLDOUT_START: "2025-07-01"
  END: "2026-01-01"
  COMPARISON_MARKET: both
  SAVE_RESULTS: true
```

Saving is off by default. Enable **5 → 5 → 14** or pass `--save-results` to
the standalone comparison. Every saved run creates a new timestamped folder
in the Git-ignored `experiments/` directory. Main menu **8** displays its
report. The folder contains the effective offline settings, profile parameters,
dataset SHA-256 digests, numerical results and Markdown report. Single-market
backtests also include `trades.csv` and `equity.csv`. The first equity row
holds starting capital. Subsequent rows mark equity at the close of the
candle identified by its UTC opening time. No exchange credentials are stored.

## Download historical candles

Main menu option **6** uses the first configured symbol and current interval.
Choose a market and a new CSV path. The download leaves existing files intact
and does not replace the data used by offline backtests.

Run `python app/past_data/futures_data.py` or `python app/past_data/spot_data.py`
to download three years of hourly XRPUSDT candles. Both accept `--symbol`,
`--interval` and `--output`. The default files are `futures_3y.csv` and
`spot_3y.csv` in the current directory. Run from the repository root to
keep downloads separate from the bundled backtest files.

## Strategy profiles

Choose **4** in the main menu. Select a futures or spot profile with **1** or
**2**, then inspect and edit its parameters with **3** or **4**. You can copy
any built-in profile to a new name. Editing an existing custom profile offers
both update and copy. Updating a profile affects every use of that name.
Cancel drops the draft. Use **5 → 7** from the main menu to persist changes.
To remove a custom profile, first switch away from it, then use **4 → 5**.

Custom names start with a lowercase letter and allow up to 40 lowercase
letters, digits and underscores. Built-in names are reserved. The same
settings work in a YAML file passed to `--overrides` or `--save-settings`.

```yaml
custom_profiles:
  trend:
    strategy: adaptive_futures
    parameters: {score_min: 0.72, allow_range: false}
  quiet:
    strategy: adaptive_spot
    parameters: {vol_mult: 1.4, require_trend: false}
strategy: {futures: trend, spot: quiet}
```

| Implementation | Available parameters |
|---|---|
| `simple` (futures) | `corrected` |
| `adaptive_futures` | `min_rr`, `adx_min`, `vol_mult`, `score_min`, `allow_range` |
| `adaptive_spot` | `min_rr`, `adx_min`, `vol_mult`, `require_above_ema200`, `require_trend` |

Reward/risk and volume multipliers must be positive. ADX ranges from 0 to 100
and the futures score ranges from 0 to 0.95. Each named record replaces the
previous definition in full. Omitted parameters use constructor defaults.
The editor saves all parameters for reproducibility. A YAML value of `null`
removes a named record. The comparison includes custom profiles alongside
the nine built-ins and records their parameters in the report.

## Strategy comparison

Main menu option **3** compares all profiles for the selected markets using the current session settings.
To save a report, run the standalone comparison from the repository root.

```bash
cd app
python -m backtest.optimize --workers 2 --output ../STRATEGY_RESULTS.md
```

The comparison also accepts `--overrides ../experiment.yaml`. Leave
`BACKTEST.LIMIT` at `null` to retain all study periods. The study evaluates
the registered profiles regardless of the configured strategy selection.

[View the saved results](STRATEGY_RESULTS.md). Training and validation rank
the profiles before the final period is run. The comparison uses the bundled
data, starts each period flat, and keeps earlier bars for indicator warmup.
Only the original baseline and the selected profile are evaluated on the
holdout, including a repeat at double costs. This command never edits the
trading configuration. Every candidate lost money in the training period,
and both selected candidates lost money on the holdout at double costs.

Set `strategy.futures` and `strategy.spot` in `app/config/user.yaml` to
select profiles for both testnet and normal backtests.

| Market | Profile | Behavior |
|---|---|---|
| Futures | `simple` (default) | Original candle and support/resistance ordering for reproducibility |
| Futures | `simple_corrected` | Passes older and newer candles chronologically and maps support and resistance to their intended inputs |
| Futures | `adaptive_60`, `adaptive_70`, `adaptive_80` | Adaptive futures strategy with minimum scores 0.60, 0.70 or 0.80 |
| Spot | `volume_10`, `volume_12` (default), `volume_15`, `volume_18` | Adaptive spot strategy requiring 1.0, 1.2, 1.5 or 1.8 times the 20-bar mean volume |

## Offline strategy selection research

Use main menu **9**, or run the study from `app/`.

```bash
python -m backtest.regimes --workers 2 --save-results --output ../REGIME_RESULTS.md
```

The study uses the same markets, profiles, costs and date boundaries as the
strategy comparison. It tests the original baseline, one fixed profile chosen
by the existing ranking, and a selector that can switch profiles at signal
time. Neither selector writes trading preferences or places orders.

At each signal close the selector checks volatility against the prior 168
hourly bars, then uses ADX and EMA direction to classify the remaining bars.
Profiles are scored on filled trades grouped by the signal's regime. Training
and validation each start flat. The selector skips a regime unless one profile
has at least ten training trades and five validation trades with a positive
mean net return in both periods. These thresholds are research assumptions.
Both selections are frozen before holdout evaluation, including the repeat
at double costs. Existing trades keep their original exits.

[Read the study and selection rules](REGIME_RESULTS.md). On the bundled data,
no futures regime qualified. The only qualifying spot regime produced four
holdout trades and lost 7.56%, while the original spot profile gained 10.00%.
These retrospective results do not support enabling automatic switching in
testnet. The data covers one pair, and the holdout dates were previously
examined. A fresh out-of-sample evaluation would be needed before deployment.

## Spot testnet

Choose **1 → 2** for public spot candles and a Binance spot testnet broker
(`API_SPOT` and `API_SPOT_SECRET`). Adaptive strategies request at least
405 closed candles so that 206 remain after EMA warmup. Spot trading uses
one symbol and a separate cash balance. Use a dedicated account and symbol.
The worker skips existing holdings and open orders, limits purchases to
99.8% of available USDT, and places a paired take-profit and stop-limit sell
order (OCO). If protection is uncertain the worker stops. Inspect balances
and orders before restarting. A stop-limit order can remain unfilled.

## Futures testnet workers

Choose **1 → 1** for Binance USD-M Futures Testnet with one-way position mode,
`API_KEY_TEST` and `API_SECRET_TEST`. The default `SYMBOL: XRPUSDT` starts one
worker. In Settings, choose **2** to enter a comma-separated symbol list.
Then choose **10** to assign each worker a futures profile, candle interval
and risk per trade. The review screen shows each effective assignment and
lookback before any exchange connection. Save with **7** in Settings.

For example, the following YAML gives XRPUSDT the global settings and
assigns BTCUSDT the `adaptive_80` profile, four-hour candles and 0.5% risk.

```yaml
SYMBOL: [XRPUSDT, BTCUSDT]
futures_workers:
  BTCUSDT:
    profile: adaptive_80
    interval: 4h
    risk_per_trade: 0.005
```

Each field inherits its global value unless overridden. Worker risk must be
positive and cannot exceed `RISK.RISK_PER_TRADE`. Both the engine and the
shared portfolio use the worker's limit. YAML overlays merge fields by
symbol. Set a field to `null` to inherit its default, or set the whole
symbol record to `null` to clear its overrides. Clear references before
removing a configured symbol or deleting an assigned profile.

Worker overrides apply only to futures testnet. Spot and offline runs use
the first symbol and their market defaults. The bundled historical files
require XRPUSDT first and a global interval of `1h`. To backtest an assigned
profile on that dataset, select it as the futures default in the session.

Each worker has its own strategy, data client, broker, risk manager and trade
state. Workers in the same supervisor share a portfolio. The defaults under
`RISK` in `app/config/default.yaml` allow two concurrent positions
(`MAX_POSITIONS`), 2% estimated risk per trade (`RISK_PER_TRADE`), 4% combined
risk (`MAX_PORTFOLIO_RISK`) and 50% for margin and costs (`MAX_MARGIN_FRACTION`).

The supervisor reserves capacity before submission and counts pending orders.
It sizes down or skips entries that exceed capacity. Estimates use USDT wallet
balance less unrealized cross losses, a 10% stop-distance buffer, 0.04% fees
and 5 basis points of slippage per fill. Local margin reservations also reduce
the free collateral budget, conservatively counting fills already reflected by
the exchange. A fill above its reservation triggers group shutdown. Capacity
returns on a definite no-fill or confirmed closure and exit cleanup.

These are entry limits for one process. They do not control manual positions,
other bots, later equity declines or losses beyond estimated fills. Offline
futures simulations apply the limits to one symbol at a time with the configured
backtest costs and simulated entry fill.

Before trading, the supervisor checks every symbol for exchange filters,
one-way mode, existing positions and open orders. A failed check or thread
startup aborts the whole group before any worker can trade. Do not trade any
configured symbol manually or from another bot while the workers run. Binance
combines one-way positions for the same symbol.

Workers evaluate completed candles and check protection each poll. Ctrl+C,
SIGTERM or a fatal worker error requests shutdown for the whole group. Each
worker finishes any in-flight entry and attempts a reduce-only market close
for its own trade. It confirms zero exposure before canceling its remaining
conditional orders. The supervisor waits for all workers to finish before
closing their connections and reporting any failures.

If an entry or shutdown cannot be confirmed, check the position, ordinary
orders and conditional orders directly on the exchange before restarting.
The engine does not recover trades after a crash or forced termination.

## Offline tests

With the project dependencies installed, run from the repository root.

```bash
cd app
python -m unittest discover -s tests -v
```

The tests use historical candles and simulated exchange responses. They require
no credentials and submit no exchange orders.
