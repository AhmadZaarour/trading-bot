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

## Single-symbol futures engine

CLI option 1 uses Binance USD-M Futures Testnet. It requires one-way position mode,
`API_KEY_TEST` and `API_SECRET_TEST`. Use a dedicated symbol with no positions or
open orders. Do not trade that symbol manually or from another bot while this
engine runs. Binance combines one-way positions for the same symbol.

The engine evaluates completed candles and checks protection on each poll.
Ctrl+C or SIGTERM requests shutdown. The worker finishes handling any in-flight
entry, then attempts a reduce-only market close. It checks for zero exposure
before canceling this run's remaining conditional orders. Missing protection or
a fatal worker error also triggers this shutdown path.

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
