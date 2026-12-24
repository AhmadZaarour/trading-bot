"""Read-only public Binance candles. No authenticated client or order endpoints."""

import pandas as pd
import requests

from past_data.klines import candle_frame
from past_data.store import Dataset


URLS = {
    "spot": "https://data-api.binance.vision/api/v3/klines",
    "futures": "https://fapi.binance.com/fapi/v1/klines",
}


def utc_now():
    return pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s")


def validate(frame, config, now):
    dataset = Dataset(config["market"], config["SYMBOL"], config["INTERVAL"])
    dataset.validate(frame, live_at=now)
    if dataset.gaps(frame):
        raise ValueError("Missing public candles. Journal unchanged.")
    if len(frame) < config["LOOKBACK"] + 201:
        raise ValueError("Insufficient public history for indicator warmup.")


def _page(url, params):
    response = requests.get(url, params=params, timeout=15, allow_redirects=False)
    response.raise_for_status()
    rows = response.json()
    if not isinstance(rows, list) or not rows or any(not isinstance(r, list) or len(r) != 12 for r in rows):
        raise ValueError("Malformed public candle response")
    return candle_frame(rows)


def fetch(config, since=None):
    """Page backwards to cover indicator warmup and any missed bars or open position."""
    url = URLS[config["market"]]
    params = {"symbol": config["SYMBOL"], "interval": config["INTERVAL"], "limit": 1000}
    pages = [_page(url, params)]
    step = pd.Timedelta(config["INTERVAL"])
    anchor = pages[0].index[-1] if since is None else since
    start = anchor - (config["LOOKBACK"] + 200) * step
    while pages[-1].index[0] > start:
        end = pages[-1].index[0]
        older = _page(url, {**params, "endTime": end.value // 1_000_000 - 1})
        if older.index[-1] != end - step:
            raise ValueError("Missing public history before the paper checkpoint.")
        pages.append(older)
    return pd.concat(reversed(pages))
