import os

import pandas as pd
from binance.client import Client

from past_data.klines import candle_frame


class BinanceDataProvider:
    def __init__(self, testnet: bool = True):
        suffix = "_TEST" if testnet else ""
        self.client = Client(
            os.getenv("API_KEY" + suffix), os.getenv("API_SECRET" + suffix), testnet=testnet
        )

    def latest_df(self, symbol: str, interval: str, limit: int) -> pd.DataFrame:
        return candle_frame(self.client.futures_klines(symbol=symbol, interval=interval, limit=limit))


class SpotDataProvider:
    def __init__(self, testnet: bool = False):
        key, secret = ("API_SPOT", "API_SPOT_SECRET") if testnet else ("API_KEY", "API_SECRET")
        self.client = Client(os.getenv(key), os.getenv(secret), testnet=testnet)

    def latest_df(self, symbol: str, interval: str, limit: int) -> pd.DataFrame:
        return candle_frame(self.client.get_klines(symbol=symbol, interval=interval, limit=limit))
