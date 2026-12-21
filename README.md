# trading-bot

Crypto trading bot with live engines and backtesting strategies.

## Run the CLI

From the repository root, run `python app/main.py`. Options 1 and 3 use Binance
testnet brokers. Options 2 and 4 run offline without API keys.

## Offline backtests

- Option 2 runs `SimpleStrategy` on futures, with long and short positions.
- Option 4 runs `AdaptiveSpotStrategy` on spot, with cash-funded longs only.

Both start with 1,000 USDT and read the hourly XRPUSDT files in `app/past_data`.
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

`BACKTEST` in `app/config/default.yaml` sets simulated price and quantity steps,
minimum order sizes, taker fees (0.04% per fill) and slippage (5 basis points
per fill). These are assumptions. Funding, liquidation, partial fills, order
book depth and spot stop-limit nonfills are not modeled. Sharpe is annualized
from bar returns using a 365-day year and zero risk-free rate.

## Futures testnet workers

CLI option 1 uses Binance USD-M Futures Testnet with one-way position mode,
`API_KEY_TEST` and `API_SECRET_TEST`. The default `SYMBOL: XRPUSDT` starts one
worker. To run multiple futures workers, replace that line in
`app/config/default.yaml` with a list such as

```yaml
SYMBOL: [XRPUSDT, BTCUSDT]
```

Only option 1 uses the full list. Spot and backtests use the first entry.
The bundled historical files require XRPUSDT first.

Each worker has its own strategy, data client, broker, risk manager and trade
state. All workers use the same account. **Risk is per trade.** There is no
portfolio limit or margin reservation yet. Concurrent entries may size against
the same available balance. Keep the single-symbol default to avoid this risk.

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

## Historical data API

- `GET /health` returns `ok`.
- `GET /api/market?dataset=futures` returns the latest price and indicators as JSON.
- `GET /api/export?dataset=spot` downloads the last 400 rows as CSV.

Both data endpoints accept `spot` or `futures` and default to `futures`. They use the bundled CSV files and work without Binance credentials.
