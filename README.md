# trading-bot

Crypto trading bot with live engines and backtesting strategies.

## Run the CLI

From the repository root, run `python app/main.py`. Options 1 and 3 use Binance
testnet brokers. Options 2 and 4 run offline without API keys.

## Settings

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

- Option 2 defaults to `SimpleStrategy` on futures, with long and short positions.
- Option 4 defaults to `AdaptiveSpotStrategy` on spot, with cash-funded longs only.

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

## Download historical candles

Run `python app/past_data/futures_data.py` or `python app/past_data/spot_data.py`
to download three years of hourly XRPUSDT candles. Both accept `--symbol`,
`--interval` and `--output`. The default files are `futures_3y.csv` and
`spot_3y.csv` in the current directory. Run from the repository root to
keep downloads separate from the bundled backtest files.

## Strategy comparison

Run the offline comparison from the repository root with the following commands.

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

## Spot testnet

Option 3 uses public spot candles and a Binance spot testnet broker
(`API_SPOT` and `API_SPOT_SECRET`). Adaptive strategies request at least
405 closed candles so that 206 remain after EMA warmup. Spot trading uses
one symbol and a separate cash balance. Use a dedicated account and symbol.
The worker skips existing holdings and open orders, limits purchases to
99.8% of available USDT, and places a paired take-profit and stop-limit sell
order (OCO). If protection is uncertain the worker stops. Inspect balances
and orders before restarting. A stop-limit order can remain unfilled.

## Futures testnet workers

CLI option 1 uses Binance USD-M Futures Testnet with one-way position mode,
`API_KEY_TEST` and `API_SECRET_TEST`. The default `SYMBOL: XRPUSDT` starts one
worker. To run multiple futures workers, add a list to
`app/config/user.yaml` as follows.

```yaml
SYMBOL: [XRPUSDT, BTCUSDT]
```

Only option 1 uses the full list. Spot and backtests use the first entry.
The bundled historical files require XRPUSDT first.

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
