# trading-bot

Crypto trading bot with live engines and backtesting strategies.

## Run the CLI

From the repository root, install the dependencies in your virtual environment
with `python -m pip install -e .`, then run `python app/main.py`.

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
| 10 | Update historical archives or check local coverage |
| 11 | Backtest multiple pairs with one shared balance on futures or spot |
| 12 | Compare entry families and exit policies in independent offline accounts |
| 13 | Run paper trading, inspect the journal and generate performance reports |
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

## Paper trading and the SQLite journal

Choose **13 → 1** to create a named virtual account. Pick one market, one
configured pair and either a profile or an entry family and exit policy.
Choose one snapshot or continuous polling. Ctrl+C stops the loop. Use
**13 → 2** to resume from the saved account. Paper mode reads public Binance
candles without credentials and simulates every fill locally. It cannot place
exchange orders. Spot allows cash-funded longs. Futures allows both directions.

Set the starting balance in **5 → 11 → 1** or `PAPER.INITIAL_BALANCE` in
YAML. The default is 1,000 USDT. Each account saves its own balance, strategy,
risk settings, interval, simulated pair filters from `portfolio_filters`,
backtest taker fee and slippage, and polling interval. Futures honors the
pair's worker overrides. Use a new account name to change assumptions.
The default database is `paper/journal.sqlite3` in the repository root, ignored
by Git. Account updates, signals, trades and fills commit together.

The same actions are available directly from a terminal.

```sh
cd app
python -m paper run --account xrp-spot --market spot --balance 2500 --once
python -m paper resume --account xrp-spot
# Stop with Ctrl+C, or run these queries from another terminal in app/
python -m paper accounts
python -m paper history --account xrp-spot
python -m paper report --account xrp-spot --period daily
python -m paper report --account xrp-spot --period weekly --output ../paper/week.md
python -m paper run --account breakout-test --market futures --family breakout --exit trailing --once
```

Use `--db PATH` before the subcommand for a separate journal. On `run`, use
`--overrides PATH` to load temporary YAML and `--symbol BTCUSDT` to select
a configured pair. Omitting the symbol selects the first pair. Family runs
default to ATR exits. Without `--once`, keep the process running to collect
new observations. Public endpoints must be accessible for the selected market.
The journal and reports work offline.

### How the simulation handles time

- Polls use `POLL_SECONDS` (30 seconds by default). Only closed candles
  produce signals. The journal records one decision per candle at the next
  open, including flat decisions and rejection reasons.
- Entries use the next open plus adverse slippage, matching the historical
  model. The first observation must arrive within two polling intervals,
  with a 10-second minimum and a cap of half a candle. This is an assumed
  fill price. Network latency, order book depth, funding and liquidations
  are outside the model.
- Active candle highs and lows can trigger protection and partial fills.
  If a single observation crosses both stop and target, the stop takes priority
  unless the opening price resolves the order. Trailing and break-even stops
  update after the close. The holding clock also advances only at the close.
- On restart, missed bars can close an existing position. Older signals
  cannot open trades. The simulator rejects stale entries and requires
  continuous candles through the saved checkpoint.

### Reading performance reports

Choose **13 → 4** for a UTC day or **13 → 5** for a Monday through Sunday
week. Reports default to the current period. On the command line,
`--date YYYY-MM-DD` selects a period containing that date and `--output`
writes a new Markdown file. **13 → 3** shows recent signals and trades.

The report assigns net trade results to the final exit, including entry and
partial-fill costs. Period fill fees are shown separately. The latest account
snapshot includes unrealized P&L in equity. The comparison shows period and
lifetime trades alongside a historical simulation with the same rules and
starting funds. Compare per-trade expectancy, win rate and profit factor
alongside the trade counts. A dash means the metric is undefined.

At creation the account freezes a reference from up to 3,000 evaluation
candles before its first live candle. It prefers matching local history
and falls back to closed candles in the public response. It excludes forced
end-of-data exits. The report identifies the source and dates or explains
why a comparison is unavailable.

## Single-pair offline backtests

- Futures backtests default to `SimpleStrategy` with long and short positions.
- Spot backtests default to `AdaptiveSpotStrategy` with cash-funded longs only.

Both start with 1,000 USDT by default. A run uses the first configured
symbol, the global interval and the selected market. It reads only local
files. Check the history path and simulated order filters before starting.
Indicators warm up before the configured lookback. When timestamps have
gaps, the simulator warns and counts observed bars only. Fills during a
missing interval cannot be reconstructed.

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
per fill). The default filters assume XRPUSDT. For other pairs, review
`STEP_SIZE`, `MIN_QTY`, `MIN_NOTIONAL` and `TICK_SIZE` under **5 → 5**.
For example, a 0.1 BTC minimum can prevent every trade in a small account.
Candle archives do not contain historical exchange filters. These are assumptions. Funding, liquidation, partial fills, order
book depth and spot stop-limit nonfills are not modeled. Sharpe is annualized
from bar returns using a 365-day year and zero risk-free rate.

## Portfolio backtests

Use **5 → 2** to set at least two symbols in fill priority order and **5 → 1**
to choose an interval. Update all their files in **10**. Choose **11 → 1**
for a futures portfolio or **11 → 2** for spot. Review the per-pair filters,
profiles, costs and shared risk limits, then start. Menu **2**, comparisons
and regime studies continue to use the first pair only. Menu **12** uses all pairs independently.

To run a temporary five-pair experiment, save this as `portfolio.yaml` and
run `python app/main.py --overrides portfolio.yaml` from the repository root.
Select **11**. Each market gets a separate run with one starting balance.

```yaml
SYMBOL: [BTCUSDT, ETHUSDT, XRPUSDT, SOLUSDT, BNBUSDT]
INTERVAL: 4h
BACKTEST:
  DATA_SOURCE: managed
  SAVE_RESULTS: true
```

- **Time alignment** uses the continuous overlap of all local files after
  applying `LIMIT` per file and excluding bars from `END` onward. Every
  pair warms up over that same range. Missing interior candles stop the run.
  The first trade signal comes after warmup, `LOOKBACK` and any `START` date.
  All remaining positions close on the final shared bar.
- **Execution** uses an independent strategy instance for each pair. Each
  signal can fill only at the next open. The simulator considers competing
  entries in `SYMBOL` order before evaluating any exits on that candle.
  A skipped order expires. A later signal can try again.
- **Capital** is shared. Each symbol can hold one position. Both markets
  enforce `MAX_POSITIONS`, per-trade risk and `MAX_PORTFOLIO_RISK`, with a
  stop-distance buffer and estimated costs. Opening losses reduce the risk
  budget. Open gains enter the equity curve and increase the budget only
  once realized. Entry limits cannot guarantee a maximum realized loss.
- **Futures** uses `MAX_LEVERAGE`, `MAX_MARGIN_FRACTION` and each worker's
  profile and risk overrides. All worker intervals must match `INTERVAL`.
  **Spot** uses the configured spot profile, accepts longs only and reserves
  purchase cost and fees against cash. Futures worker overrides have no effect.
- **Filters** are illustrative assumptions in `portfolio_filters` in
  `app/config/default.yaml`. These replace the four single-pair filter fields
  for portfolio runs. Overrides merge by market, symbol and field. To add
  a pair, supply all four positive fields for its market. For example, this
  YAML changes only the simulated minimum notional on BTCUSDT futures.

```yaml
portfolio_filters:
  futures:
    BTCUSDT: {MIN_NOTIONAL: 50}
```

The report shows portfolio return and drawdown, peak simultaneous positions,
and each symbol's trades, wins, unfilled signals and net profit or loss.
Saved experiments include each dataset's hash, a trade log with symbols,
and one equity value per shared close after the initial balance.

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

## Trade analytics

Single-pair and portfolio runs (menus **2** and **11**) calculate these
statistics automatically. Enable **5 → 5 → 14** to save results. Open **8**
to read a saved report. [Read the five-pair analysis](TRADE_ANALYTICS.md)
for an example with cost and risk sensitivity checks.

- **Profit factor** divides total net gains on winners by the absolute total
  net losses on losers. With no losses, the report shows ∞ for positive
  gains and a dash otherwise. Both cases export as null in JSON. **Expectancy**
  averages net P&L across all closed trades, including break-evens.
- **Risk units (R)** use the absolute entry-to-stop distance times quantity.
  Mean net R weights trades equally. Risk-weighted R divides total net P&L
  by total initial risk. Compare both to check the impact of sizing.
- **Maximum adverse and favorable excursions (MAE and MFE)** measure the
  largest moves against and in favor of the position from the slipped entry
  price. Both are nonnegative and exclude fees. Each trade records USDT,
  percentage points of entry price and R. For stops and targets we know
  only the exit candle's open and trigger or gap price before closure.
  The simulation excludes its unordered extremes. Timeouts and final closes
  include the whole candle. Report tables show mean excursions in R.
- **Longest losing streak** counts consecutive negative net outcomes in exit
  order. Break-evens reset it. Simultaneous exits follow simulator order.
- **Breakdowns** group trades by side, pair, exit reason, outcome, UTC entry
  hour and weekday, and the [market regime](#offline-strategy-selection-research)
  at the preceding signal close. Fewer than 168 prior indicator bars yield
  `unknown`. Only groups with trades appear. Timing groups describe the
  sample and can be noisy.

Saved runs add individual measurements to `trades.csv`, aggregate and grouped
statistics to `analytics.csv` and `results.json` under `results.analytics`,
and tables to `report.md`. The CSV field `quote_pnl` uses observed market
prices with quantities held fixed. Subtract `slippage_cost` and `fees` to
recover net `pnl`. Older saved runs remain unchanged.

## Manage historical candles

Select **10** to update or check one or more pairs and intervals. Enter
comma-separated values in the menu. Updates use Binance's public spot and
USD-M futures archives without API keys. To populate the same files from
the command line, run from the repository root.

```bash
cd app
python -m past_data.manage --symbols BTCUSDT ETHUSDT SOLUSDT XRPUSDT BNBUSDT --intervals 15m 1h 4h
python -m past_data.manage --symbols BTCUSDT ETHUSDT SOLUSDT XRPUSDT BNBUSDT --intervals 15m 1h 4h --check
```

- `--market` accepts `both` (default), `spot` or `futures`. The default interval
  is `1h`. Supported intervals are `1m`, `3m`, `5m`, `15m`, `30m`, `1h`, `2h`,
  `4h`, `6h`, `8h`, `12h` and `1d`.
- Dates default to the last three calendar years through yesterday UTC.
  For example, `--start 2024-01-01 --end 2025-01-01` covers 2024. Use the same
  window for `--check` to verify coverage including the first and last bars.
- Files live under `data/<market>/<symbol>/<interval>.parquet` and are ignored by
  Git. Repeat the update to fill missing timestamps and extend coverage. Existing
  rows stay in place, including those outside the requested window. A complete
  window needs no download. Archive publication can lag, especially for yesterday.
- `--check` works offline. Validation checks file identity, chronological order,
  duplicate timestamps, interval alignment, candle close times, prices and
  volume. Updates replace each file atomically after validation. Both commands
  exit with a nonzero status on errors or missing candles in the requested window.
  Missing bars are never fabricated.

Set `BACKTEST.DATA_SOURCE` under **5 → 5 → 15** to control offline runs.

| Value | History used |
|---|---|
| `auto` (default) | Use the matching Parquet file if present, otherwise use the bundled file for hourly XRPUSDT only. |
| `managed` | Require the matching Parquet file. |
| `bundled` | Use the original hourly XRPUSDT CSV files in `app/past_data` to reproduce earlier studies. |

A comparison across both markets requires the same source type for both.
A corrupt managed file fails validation. The bundled files exclude the last
row because it may be unfinished. The bundled spot file retains a short
candle at 2023-03-24 12:00 UTC and lacks the following hour. Managed history
keeps the last complete candle. Changing the source or extending the files
can change results. Saved experiments record the resolved source and file hashes.

### Separate CSV exports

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

## Entry and exit strategy study

Choose **12** to run one entry family with one exit policy, hold one side
fixed while varying the other, or run every combination. The study uses all
configured symbols, the global interval, risk limits, `portfolio_filters` and
`BACKTEST.COMPARISON_MARKET`. Each pair starts each period with its own cash
balance. Worker assignments and trading preferences have no effect on entry
or exit selection. You can also use these rules for simulated paper trades in menu **13**.

| Entry family | Long signal at the close |
|---|---|
| `trend_following` | EMA 20 above 50 above 200, ADX at least 22, price crosses back above EMA 20 after a pullback |
| `breakout` | Close above the previous 20-bar high, prior range at most six prior ATRs, volume at least 1.5 times the previous 20-bar mean |
| `mean_reversion` | ADX below 20, previous close below the lower Bollinger Band with RSI below 30, current close back inside the bands |
| `momentum` | Six-bar return above 1% and greater than the previous six-bar return, RSI crosses up through 60 |
| `multi_timeframe` | Close above the previous eight-bar high while the latest complete higher candle closes above EMA 20 above EMA 50 |

Futures also allow the mirrored short rules, with RSI above 70 for overbought
reversals and crossing down through 40 for negative momentum. Spot allows
longs only. Higher candles combine four complete lower candles in UTC bins
anchored to the Unix epoch. A two-hour study therefore uses eight-hour trend
direction. An incomplete higher candle cannot influence the entry signal.

| Exit policy | Behavior |
|---|---|
| `fixed_rr` | 1% stop distance and 2% profit target |
| `atr` | Reference stop distance of 1.5 signal-bar ATRs and a target at twice that distance |
| `trailing` | Tighten the ATR stop using each completed bar's favorable extreme minus 1.5 current ATRs for longs, plus for shorts |
| `break_even` | Move the stop to the entry price after a 1 R favorable move. Fees, tick rounding and slippage can still cause a loss |
| `partial` | Take half at 1 R, rounded down to the quantity step, and leave the rest protected. Keep the full position if either leg fails minimum size checks |
| `dynamic` | Exit at the next open after a close on the adverse side of EMA 20. Protective gaps take precedence |

The last four policies start with the reference ATR stop and target.
Brackets use the next open's slipped fill and exchange tick rounding.
Stop changes take effect on the next candle. A gap uses the open. If both
protective levels are touched inside one candle, the stop takes priority.
Each partial fill incurs slippage and fees. The remaining quantity determines
open equity, and both legs count as one closed trade. All policies retain
the holding limit and close remaining positions on the last bar.

### Reproduce the studies

From the repository root, run the following with the default risk and cost
assumptions. Only the history update commands require network access.

```bash
cd app
python -m past_data.manage --symbols BTCUSDT ETHUSDT XRPUSDT SOLUSDT BNBUSDT --intervals 2h --start 2021-10-01 --end 2023-01-01
python -m past_data.manage --market futures --symbols BTCUSDT ETHUSDT XRPUSDT SOLUSDT BNBUSDT --intervals 2h --start 2020-10-01 --end 2021-10-01
python -m backtest.study --overrides ../examples/strategy-study.yaml --save-results
python -m backtest.study --overrides ../examples/strategy-study-2021.yaml --save-results
```

For a subset, add `--families breakout momentum --exits atr trailing`.
Use `--output report.md` for a standalone report. For the interactive version,
run `python main.py --overrides ../examples/strategy-study.yaml` from `app`,
then choose **12**. Enable saving to reopen the report with **8**. Each saved
study includes `study.csv` with one row per market, symbol, family, policy
and period, plus the settings, file hashes and JSON results.

The study applies the candle limit to history ending before `BACKTEST.END`.
This keeps the warmup stable as new files arrive. Allow at least 199 raw
indicator warmup bars plus the greater of 203 bars and `LOOKBACK` before
`START`. Each stage computes features only through its own exclusive end.
The same rules run in development, validation and holdout, followed by a
holdout replay at double fees and slippage. No optimizer fits parameters
or selects exits. A comparison requires continuous history and matching
evaluation dates. When published monthly data omits bars, menu **10** tries
the corresponding daily archives before reporting gaps.

### Findings

[2022 spot and futures results](STRATEGY_STUDY.md) ·
[2021 futures results](STRATEGY_STUDY_2021.md)

Each study reserves September through December for evaluation after the
January–April and May–August periods. The 2022 data came from a separate
historical range from the earlier portfolio analytics. The second study
replayed the same rules on an earlier year. Several 2021 spot archives
contained short candles, so the second study covers only futures.

No combination earned positive average returns across all three periods
within a market and year. Mean reversion with the ATR exit had positive
holdout returns in both futures studies, with just five trades in 2021
and four in 2022 across all five pairs. That sample is too small to justify
changing trading defaults. These are retrospective tests with correlated
markets, multiple comparisons and simulated exchange rules.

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
the profiles before the final period is run. The saved report used bundled
history. New comparisons use the configured source, start each period flat
and keep earlier bars for indicator warmup.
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
bars at the selected interval, then uses ADX and EMA direction to classify the remaining bars.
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

Worker overrides apply to futures testnet and futures portfolio backtests.
Spot testnet and single-pair backtests use the first symbol and their market defaults. The bundled historical files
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
futures simulations apply the limits to the selected account using the
configured costs and simulated fill. Portfolio runs share one set of limits.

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
