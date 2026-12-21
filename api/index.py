import json
import sys
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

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
    def _respond(self, status, body, content_type="text/plain", filename=None):
        self.send_response(status)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        if filename:
            self.send_header("Content-Disposition", f"attachment; filename={filename}")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ("/health", "/api/health"):
            return self._respond(200, b"ok")

        market = parsed.path in ("/api/market", "/market")
        if not market and parsed.path not in ("/api/export", "/export"):
            return self._respond(404, b"not found")

        dataset = parse_qs(parsed.query).get("dataset", ["futures"])[0]
        try:
            df = load_ohlcv(dataset)
            if market:
                latest = df.iloc[-1]
                payload = {
                    "dataset": dataset,
                    "rows": len(df),
                    "latest": {key: float(latest[key]) for key in ("close", "rsi", "atr", "adx")},
                }
                body = json.dumps(payload).encode()
            else:
                columns = ["open", "high", "low", "close", "volume", "ema_20", "ema_50", "rsi", "atr", "adx"]
                body = df[columns].tail(400).round(8).to_csv(index=True).encode()
        except Exception as exc:
            return self._respond(500, json.dumps({"error": str(exc)}).encode(), "application/json")

        if market:
            return self._respond(200, body, "application/json")
        name = "futures" if dataset == "futures" else "spot"
        return self._respond(200, body, "text/csv", f"{name}_useful_data.csv")
