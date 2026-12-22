"""Manage spot and USD-M futures history. Run from app with python -m past_data.manage."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import pandas as pd
import requests

from config.validation import configured_symbols, iso_date
from past_data.archives import archive_session, sync
from past_data.store import Dataset, INTERVALS, utc_today


def datasets(market, symbols, intervals):
    markets = ("spot", "futures") if market == "both" else (market,)
    pairs = configured_symbols(symbols)
    if not intervals or len(set(intervals)) != len(intervals):
        raise ValueError("Choose one or more distinct candle intervals")
    return [Dataset(*key) for key in product(markets, pairs, intervals)]


def date_window(start=None, end=None):
    end = pd.Timestamp(iso_date(end)) if end else utc_today()
    start = pd.Timestamp(iso_date(start)) if start else end - pd.DateOffset(years=3)
    if not start < end <= utc_today():
        raise ValueError("Expected start < end <= today in UTC")
    return start, end


def manage(items, start, end, *, check=False, workers=2):
    def process(dataset):
        label = f"{dataset.market} {dataset.symbol} {dataset.interval}"
        try:
            if check:
                frame = dataset.read()
                in_window = (frame.index >= start) & (frame.index < end)
                missing = (end - start) // dataset.step - in_window.sum()
                detail = (f"{len(frame)} candles from {frame.index[0]} to {frame.index[-1]}, "
                          f"{missing} missing in requested window")
            else:
                with archive_session() as session:
                    result = sync(dataset, start, end, session)
                missing = result.missing
                detail = f"{result.added} added, {result.total} stored, {missing} missing in requested window"
            return f"{label}  {detail}", bool(missing == 0)
        except (OSError, ValueError, requests.RequestException) as exc:
            return f"{label}  Failed. {exc}", False

    complete = True
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for line, ok in pool.map(process, items):
            print(line, flush=True)
            complete &= ok
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("spot", "futures", "both"), default="both")
    parser.add_argument("--symbols", nargs="+", required=True)
    parser.add_argument("--intervals", nargs="+", choices=INTERVALS, default=["1h"])
    parser.add_argument("--start", help="Inclusive UTC date, default three years before end")
    parser.add_argument("--end", help="Exclusive UTC date, default today")
    parser.add_argument("--check", action="store_true", help="Validate local files without network access")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    try:
        items = datasets(args.market, args.symbols, args.intervals)
        start, end = date_window(args.start, args.end)
    except ValueError as exc:
        parser.error(str(exc))
    if not manage(items, start, end, check=args.check, workers=args.workers):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
