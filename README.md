# trading-bot

Crypto trading bot with live engines and backtesting strategies.

## Run the CLI

From the repository root, run the following commands so the CLI can find its configuration.

```bash
cd app
python main.py
```

The CLI connects to Binance before displaying the menu, including for backtests.

## Historical data API

- `GET /health` returns `ok`.
- `GET /api/market?dataset=futures` returns the latest price and indicators as JSON.
- `GET /api/export?dataset=spot` downloads the last 400 rows as CSV.

Both data endpoints accept `spot` or `futures` and default to `futures`. They use the bundled CSV files and work without Binance credentials.
