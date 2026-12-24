"""Atomic account checkpoints, signal decisions and simulated fills in SQLite."""

import json
from pathlib import Path
import sqlite3

import pandas as pd


DEFAULT_DB = Path(__file__).resolve().parents[2] / "paper" / "journal.sqlite3"
SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    name TEXT PRIMARY KEY, created TEXT NOT NULL, config TEXT NOT NULL, baseline TEXT NOT NULL,
    balance REAL NOT NULL, equity REAL NOT NULL, last_bar TEXT, observed TEXT, mark REAL
);
CREATE TABLE IF NOT EXISTS signals (
    account TEXT REFERENCES accounts(name), time TEXT NOT NULL, side TEXT, status TEXT NOT NULL,
    reason TEXT NOT NULL, quote REAL, stop REAL, target REAL, PRIMARY KEY(account, time)
);
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY, account TEXT REFERENCES accounts(name), side TEXT NOT NULL,
    entry_time TEXT NOT NULL, entry REAL NOT NULL, qty REAL NOT NULL, stop REAL, target REAL,
    exit_time TEXT, exit_price REAL, reason TEXT, pnl REAL, fees REAL, net_r REAL, details TEXT NOT NULL,
    UNIQUE(account, entry_time)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_position ON trades(account) WHERE exit_time IS NULL;
CREATE TABLE IF NOT EXISTS fills (
    trade_id INTEGER REFERENCES trades(id), kind TEXT NOT NULL, time TEXT NOT NULL, price REAL NOT NULL,
    qty REAL NOT NULL, fee REAL NOT NULL, PRIMARY KEY(trade_id, kind)
);
"""


def connect(path=DEFAULT_DB):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    db.execute("PRAGMA journal_mode = WAL")
    db.executescript(SCHEMA)
    return db


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, default=str)


def validate_name(name):
    if not name.strip() or len(name) > 80 or not name.isprintable():
        raise ValueError("Choose a nonempty paper account name of at most 80 printable characters.")


def account(db, name):
    return db.execute("SELECT * FROM accounts WHERE name=?", (name,)).fetchone()


def position(db, name):
    row = db.execute("SELECT details FROM trades WHERE account=? AND exit_time IS NULL", (name,)).fetchone()
    if row is None:
        return None
    trade = json.loads(row["details"])
    trade["entry_time"] = pd.Timestamp(trade["entry_time"])
    return trade


def open_position(db, name, trade):
    cursor = db.execute("""INSERT INTO trades(account,side,entry_time,entry,qty,stop,target,details)
                           VALUES (?,?,?,?,?,?,?,?)""",
                        (name, trade["side"], str(trade["entry_time"]), trade["entry"], trade["qty"],
                         trade["sl"], trade["tp"], encode(trade)))
    db.execute("INSERT INTO fills VALUES (?,?,?,?,?,?)",
               (cursor.lastrowid, "entry", str(trade["entry_time"]), trade["entry"], trade["qty"], trade["entry_fee"]))


def checkpoint(db, name, trade, time, partial, closing):
    key = (name, str(trade["entry_time"]))
    if partial or closing:
        ident = db.execute("SELECT id FROM trades WHERE account=? AND entry_time=?", key).fetchone()[0]
        if partial:
            db.execute("INSERT INTO fills VALUES (?,?,?,?,?,?)",
                       (ident, "partial", str(time), trade["partial_price"], trade["partial_qty"], trade["partial_fee"]))
        if closing:
            db.execute("INSERT INTO fills VALUES (?,?,?,?,?,?)",
                       (ident, "exit", str(time), trade["exit_price"], trade.get("remaining_qty", trade["qty"]),
                        trade["exit_fee"] - trade.get("partial_fee", 0.)))
    db.execute("""UPDATE trades SET details=?,stop=?,exit_time=?,exit_price=?,reason=?,pnl=?,fees=?,net_r=?
                  WHERE account=? AND entry_time=?""",
               (encode(trade), trade["sl"], str(time) if closing else None, trade.get("exit_price"),
                trade.get("exit_reason"), trade.get("pnl"), trade.get("fees"), trade.get("net_r"), *key))
