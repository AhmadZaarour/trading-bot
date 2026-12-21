from abc import ABC, abstractmethod


class Strategy(ABC):
    def evaluate(self, df):
        """Evaluate the latest prepared candle using the backtest signal logic."""
        return self.test_evaluate(df, len(df) - 1)

    @abstractmethod
    def test_evaluate(self, df, i):
        """Return a signal and, for entries, the entry, stop and target prices."""
