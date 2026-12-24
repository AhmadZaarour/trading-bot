"""Poll the public feed and resume only from an account's committed state."""

import json
import sqlite3
import time

import pandas as pd
import requests

from paper import feed, journal, reports
from paper.engine import process


ERRORS = (OSError, ValueError, sqlite3.Error, requests.RequestException)


def saved_config(db, name):
    return json.loads(reports.require_account(db, name)["config"])


def run(db, name, config, once=False):
    journal.validate_name(name)
    state = journal.account(db, name)
    if state and state["config"] != journal.encode(config):
        raise ValueError("Different settings for this account. Resume its saved configuration or use a new name.")
    print(f"Paper only · {name} · {reports.describe(config)} · public data, simulated fills", flush=True)
    poll = config["POLL_SECONDS"]
    delay = poll
    while True:
        trade = journal.position(db, name)
        since = pd.Timestamp(state["last_bar"]) if state else None
        if trade:
            since = min(since, trade["entry_time"])
        try:
            frame = feed.fetch(config, since)
            now = feed.utc_now()
            # A request can straddle a candle boundary. Wait for the new bar before acting.
            if not once and frame.index[-1] != now.floor(config["INTERVAL"]):
                print("Waiting for the current UTC candle. Journal unchanged.", flush=True)
                time.sleep(poll)
                continue
        except requests.RequestException as exc:
            code = exc.response.status_code if exc.response is not None else None
            if once or (code is not None and code < 500 and code != 429):
                raise
            delay = max(60 if code == 429 else 1, min(300, delay * 2))
            print(f"Data unavailable · {exc} · retry in {delay}s", flush=True)
            time.sleep(delay)
            continue
        delay = poll
        state = process(db, name, config, frame, now)
        print(reports.history(db, name, 1), flush=True)
        if once:
            return
        time.sleep(poll)
