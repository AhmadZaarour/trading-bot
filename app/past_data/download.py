"""Shared three-year candle downloader for the two market-specific CLIs."""

import argparse
import os
import time
from datetime import datetime, timedelta, timezone

from binance.client import Client

if __package__:
    from .klines import candle_frame
else:
    from klines import candle_frame


def collect_last_three_years(fetch, symbol, interval, limit, sleep_s):
    end = datetime.now(timezone.utc)
    end_ms = int(end.timestamp() * 1000)
    next_start = int((end - timedelta(days=365 * 3)).timestamp() * 1000)
    klines = []
    while next_start < end_ms:
        batch = fetch(
            symbol=symbol, interval=interval, startTime=next_start, endTime=end_ms, limit=limit
        )
        if not batch:
            break
        klines.extend(batch)
        next_start = batch[-1][6] + 1
        if len(batch) < limit:
            break
        time.sleep(sleep_s)
    return candle_frame(klines)


def fetch_history(market, symbol, interval, limit=1000, sleep=0.6, testnet=False):
    suffix = "_TEST" if testnet else ""
    client = Client(
        os.getenv("API_KEY" + suffix), os.getenv("API_SECRET" + suffix), testnet=testnet
    )
    try:
        fetch = client.futures_klines if market == "futures" else client.get_klines
        return collect_last_three_years(fetch, symbol, interval, limit, sleep)
    finally:
        client.close_connection()


def main(market):
    parser = argparse.ArgumentParser(description=f"Download three years of {market} candles.")
    parser.add_argument("--symbol", default="XRPUSDT")
    parser.add_argument("--interval", default="1h")
    parser.add_argument("--output", default=f"{market}_3y.csv", help="Output CSV filename.")
    parser.add_argument("--limit", type=int, default=1000, help="Max klines per request (<=1000).")
    parser.add_argument("--sleep", type=float, default=0.6, help="Delay between requests in seconds.")
    parser.add_argument("--testnet", action="store_true", help="Use Binance testnet credentials.")
    args = parser.parse_args()

    df = fetch_history(market, args.symbol, args.interval, args.limit, args.sleep, args.testnet)
    df.to_csv(args.output, index_label="open_time")
    print(f"Saved {len(df)} rows to {args.output}")
