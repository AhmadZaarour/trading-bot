"""Offline coverage for the shared spot and futures candle paths."""

import unittest
from unittest.mock import patch

import pandas as pd

from engine.data import BinanceDataProvider, SpotDataProvider
from past_data import download


def candle(timestamp):
    return [timestamp, "1", "3", "0.5", "2", "12.5", timestamp + 999, "0", 10, "0", "0", "0"]


class CandleTests(unittest.TestCase):
    def test_providers_use_matching_exchange_and_numeric_columns(self):
        for provider, method in [(BinanceDataProvider, "futures_klines"), (SpotDataProvider, "get_klines")]:
            with self.subTest(provider=provider), patch("engine.data.Client") as client:
                fetch = getattr(client.return_value, method)
                fetch.return_value = [candle(1000)]
                frame = provider(testnet=True).latest_df("XRPUSDT", "1h", 1)
                fetch.assert_called_once_with(symbol="XRPUSDT", interval="1h", limit=1)
                self.assertEqual(frame.index[0], pd.Timestamp("1970-01-01 00:00:01"))
                self.assertEqual(frame["volume"].iloc[0], 12.5)
                self.assertEqual(frame["close"].iloc[0], 2.0)

    def test_download_defaults_and_symbol_override(self):
        cases = [("spot", "get_klines", [], "XRPUSDT"),
                 ("futures", "futures_klines", ["--symbol", "BTCUSDT"], "BTCUSDT")]
        for market, method, options, symbol in cases:
            with self.subTest(market=market), patch("past_data.download.Client") as client, \
                    patch("sys.argv", ["download", "--limit", "2", "--sleep", "0", *options]), \
                    patch.object(pd.DataFrame, "to_csv", autospec=True) as save:
                fetch = getattr(client.return_value, method)
                fetch.side_effect = [[candle(1000), candle(2000)], [candle(3000)]]
                download.main(market)
                self.assertEqual(fetch.call_args.kwargs["startTime"], 3000)
                self.assertEqual(fetch.call_args.kwargs["symbol"], symbol)
                self.assertEqual(len(save.call_args.args[0]), 3)
                self.assertEqual(save.call_args.args[1], f"{market}_3y.csv")
                client.return_value.close_connection.assert_called_once()
