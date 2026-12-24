"""Incrementally synchronize published Binance public archives, without API keys."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile, ZipFile

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from past_data.klines import COLUMNS
from past_data.store import Dataset, PRICES, utc_today


def archive_session():
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=3, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))))
    return session


def fetch_archive(session, dataset, period):
    """Read a monthly or daily ZIP. Missing archives remain visible as missing bars."""
    market = "spot" if dataset.market == "spot" else "futures/um"
    frequency = "monthly" if len(period) == 7 else "daily"
    base = f"https://data.binance.vision/data/{market}/{frequency}/klines"
    name = f"{dataset.symbol}-{dataset.interval}-{period}"
    response = session.get(f"{base}/{dataset.symbol}/{dataset.interval}/{name}.zip", timeout=30)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    try:
        with ZipFile(BytesIO(response.content)) as archive:
            raw = archive.read(f"{name}.csv")
    except (BadZipFile, KeyError) as exc:
        raise ValueError(f"Invalid archive {name}") from exc
    # Futures archives may have a header. Spot timestamps switched from ms to µs in 2025.
    # Convert decimal strings directly to floats for consistent rounding across pandas versions.
    decimals = [*PRICES, "volume"]
    frame = pd.read_csv(BytesIO(raw), header=None, names=COLUMNS, skiprows=int(raw.startswith(b"open_time,")),
                        usecols=range(7), dtype=dict.fromkeys(decimals, str))
    frame[decimals] = frame[decimals].astype(float)
    for key in ("open_time", "close_time"):
        if not pd.api.types.is_integer_dtype(frame[key]):
            raise ValueError(f"Invalid {key} in {name}")
        if (frame[key] >= 10**15).all():
            remainder = 0 if key == "open_time" else 999
            if (frame[key] % 1000 != remainder).any():
                raise ValueError(f"Invalid microsecond {key} in {name}")
            frame[key] = frame[key] // 1000
    frame["open_time"] = pd.to_datetime(frame["open_time"], unit="ms")
    frame = frame.set_index("open_time")
    if not frame.index.strftime("%Y-%m" if frequency == "monthly" else "%Y-%m-%d").isin([period]).all():
        raise ValueError(f"Unexpected candle dates in {name}")
    return dataset.validate(frame)


@dataclass(frozen=True)
class Update:
    added: int
    total: int
    missing: int


def sync(dataset: Dataset, start, end, session):
    """Fill the requested [start, end) UTC days. Retain data outside the request."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if any(d.tz is not None or d != d.normalize() for d in (start, end)) or not start < end <= utc_today():
        raise ValueError("Expected UTC dates with start < end <= today")
    expected = pd.date_range(start, end, freq=dataset.step, inclusive="left", name="open_time")
    old = dataset.read() if dataset.path.exists() else None
    missing = expected if old is None else expected.difference(old.index)
    additions = []
    days = missing.normalize().unique()
    months = days.to_period("M")
    current = utc_today().to_period("M")
    for month in months.unique():
        frame = None
        if month < current:
            frame = fetch_archive(session, dataset, str(month))
        left, right = missing.searchsorted([month.start_time, (month + 1).start_time])
        remaining = missing[left:right]
        if frame is not None:
            additions.append(frame.loc[frame.index.isin(remaining)])
            # Published monthly files can omit whole days or individual candles.
            # Ask for only the timestamps still absent after the monthly import.
            remaining = remaining.difference(frame.index)
        elif month < current - 1:
            continue
        for day in remaining.normalize().unique():
            daily = fetch_archive(session, dataset, day.strftime("%Y-%m-%d"))
            if daily is not None:
                additions.append(daily.loc[daily.index.isin(remaining)])
    added = sum(map(len, additions))
    if added:
        frames = additions if old is None else [old, *additions]
        dataset.write(pd.concat(frames).sort_index())
    total = added + (len(old) if old is not None else 0)
    return Update(added, total, len(missing) - added)
