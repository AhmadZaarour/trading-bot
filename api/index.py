from __future__ import annotations

from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse
import json
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from indicators.features import add_indicators  # noqa: E402


def load_ohlcv(dataset: str) -> pd.DataFrame:
    path = ROOT / ("app/past_data/futures_3y.csv" if dataset == "futures" else "app/past_data/spot_3y.csv")
    df = pd.read_csv(path)
    if "open_time" in df.columns:
        df["open_time"] = pd.to_datetime(df["open_time"])
        df = df.set_index("open_time")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    return add_indicators(df)


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(parsed.query).items()}

        if parsed.path in ("/api/market", "/market"):
            try:
                dataset = query.get("dataset", "futures")
                df = load_ohlcv(dataset)
                latest = df.iloc[-1]
                payload = {
                    "dataset": dataset,
                    "rows": int(len(df)),
                    "latest": {
                        "close": float(latest["close"]),
                        "rsi": float(latest["rsi"]),
                        "atr": float(latest["atr"]),
                        "adx": float(latest["adx"]),
                    },
                }
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(data)
                return
            except Exception as exc:
                self.send_response(500)
                self.send_header("Content-type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
                return

        if parsed.path in ("/api/export", "/export"):
            try:
                dataset = query.get("dataset", "futures")
                df = load_ohlcv(dataset)
                export = (
                    df[["open", "high", "low", "close", "volume", "ema_20", "ema_50", "rsi", "atr", "adx"]]
                    .tail(400)
                    .round(8)
                )
                csv_data = export.to_csv(index=True).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", f"attachment; filename={dataset}_useful_data.csv")
                self.end_headers()
                self.wfile.write(csv_data)
                return
            except Exception as exc:
                self.send_response(500)
                self.send_header("Content-type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))
                return

        if parsed.path in ("/health", "/api/health"):
            self.send_response(200)
            self.send_header("Content-type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"ok")
            return

        self.send_response(404)
        self.send_header("Content-type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"not found")
