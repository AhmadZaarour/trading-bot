"""Offline research only. Freeze profile selection before the holdout is evaluated."""

from concurrent.futures import ProcessPoolExecutor
from statistics import fmean

import numpy as np

from backtest.experiments import metrics, save_experiment
from backtest.optimize import candidates, periods, select, simulate_period, study_cli
from strategy.profiles import DEFAULTS, strategy_factory


REGIMES = ("volatile", "uptrend", "downtrend", "range")
WINDOW = 168
VOLATILITY_MULTIPLE = 1.5
TREND_ADX = 25
MIN_TRAIN = 10
MIN_VALIDATION = 5


def classify(frame, i):
    """Use the signal close and prior candles only, even when given a longer frame."""
    if i < WINDOW:
        return None
    row = frame.iloc[i]
    history = frame.iloc[i - WINDOW:i]
    typical = np.median(history["atr"].to_numpy() / history["close"].to_numpy())
    if row["atr"] / row["close"] >= VOLATILITY_MULTIPLE * typical and typical > 0:
        return "volatile"
    if row["adx"] >= TREND_ADX:
        if row["ema_20"] > row["ema_50"]:
            return "uptrend"
        if row["ema_20"] < row["ema_50"]:
            return "downtrend"
    return "range"


class TaggedProfile:
    """Attribute a filled trade to the signal bar, never to the later fill or exit."""

    def __init__(self, strategy):
        self.strategy = strategy
        self.by_entry = {}

    def test_evaluate(self, frame, i):
        signal = self.strategy.test_evaluate(frame, i)
        if signal and signal.get("signal"):
            self.by_entry[i + 1] = classify(frame, i)
        return signal


def calibration(job):
    config, market, name, period = job
    strategy = TaggedProfile(strategy_factory(config, market, name)())
    trades, curve = simulate_period(config, market, strategy, period)
    returns = {regime: [] for regime in REGIMES}
    balance = curve[0]
    for trade in trades:
        regime = strategy.by_entry[trade["entry_i"]]
        if regime is not None:
            returns[regime].append(trade["pnl"] / balance)
        balance += trade["pnl"]
    stats = metrics(trades, curve)
    stats["regimes"] = {
        key: {"count": len(values), "mean": fmean(values) if values else None}
        for key, values in returns.items()
    }
    return stats


def regime_scores(rows, regime):
    """Return the weaker of two mean net trade returns for sufficiently sampled profiles."""
    scores = {}
    for name, samples in rows.items():
        train = samples["train"]["regimes"][regime]
        validation = samples["validation"]["regimes"][regime]
        if train["count"] >= MIN_TRAIN and validation["count"] >= MIN_VALIDATION:
            scores[name] = min(train["mean"], validation["mean"])
    return scores


def choose_routes(rows):
    routes = {}
    for regime in REGIMES:
        scores = regime_scores(rows, regime)
        best = max(scores, key=scores.get) if scores else None
        routes[regime] = best if best and scores[best] > 0 else None
    return routes


class RegimeSelector:
    """Backtester calls this only when flat. Open positions retain their original exits."""

    def __init__(self, routes, strategies):
        self.routes = routes.copy()
        self.strategies = strategies
        self.by_entry = {}

    def test_evaluate(self, frame, i):
        regime = classify(frame, i)
        name = self.routes.get(regime)
        if name is None:
            return None
        signal = self.strategies[name].test_evaluate(frame, i)
        if signal and signal.get("signal"):
            self.by_entry[i + 1] = regime
        return signal


def evaluate_policy(job):
    config, market, policy, period = job
    # A string denotes one fixed profile. None is the fallback if none qualify.
    if isinstance(policy, str):
        strategy = strategy_factory(config, market, policy)()
    else:
        routes = policy or dict.fromkeys(REGIMES)
        strategies = {name: strategy_factory(config, market, name)() for name in set(routes.values()) if name}
        strategy = RegimeSelector(routes, strategies)
    trades, curve = simulate_period(config, market, strategy, period)
    result = metrics(trades, curve)
    if isinstance(policy, dict):
        counts = dict.fromkeys(REGIMES, 0)
        for trade in trades:
            counts[strategy.by_entry[trade["entry_i"]]] += 1
        result["by_regime"] = counts
    return result


def study(config, run_jobs):
    periods(config)
    catalog = candidates(config)
    fit = {market: {name: {} for name in profiles} for market, profiles in catalog.items()}
    jobs = [(config, market, name, period) for market, profiles in catalog.items()
            for name in profiles for period in ("train", "validation")]
    for (_, market, name, period), stats in zip(jobs, run_jobs(calibration, jobs), strict=True):
        fit[market][name][period] = stats

    # Freeze both policies for all markets before any holdout job starts.
    results = {}
    tests = []
    for market, rows in fit.items():
        policies = {"baseline": DEFAULTS[market], "selected": select(rows), "regime": choose_routes(rows)}
        results[market] = {"fit": rows, "policies": policies, "tests": {name: {} for name in policies}}
        for name, policy in policies.items():
            for period in ("holdout", "double_cost"):
                tests.append((market, name, period, (config, market, policy, period)))
    jobs = [job for _, _, _, job in tests]
    for (market, name, period, _), stats in zip(tests, run_jobs(evaluate_policy, jobs), strict=True):
        results[market]["tests"][name][period] = stats
    return results


def report(config, results):
    settings = config["BACKTEST"]
    windows = periods(config)
    start, validation = windows["train"]
    holdout, end = windows["holdout"]
    interval = "hourly" if config["INTERVAL"] == "1h" else config["INTERVAL"]
    lines = [
        f"# Offline strategy selection · {config['SYMBOL']} {interval} candles", "",
        f"Training starts {start or 'after warmup'}. Validation starts {validation}. "
        f"The holdout starts {holdout} and ends {('before ' + end) if end else 'at the last closed bar'}. "
        f"Each period begins flat with {settings['INITIAL_BALANCE']:,} USDT. "
        f"Each fill costs {settings['TAKER_FEE']:.3%} in fees and {settings['SLIPPAGE_BPS']} bps of slippage. "
        "The stress test doubles both costs without reselecting profiles.", "",
        "The baseline uses the original profile. The fixed selection uses the strategy comparison's "
        "training and validation ranking. The regime selector decides only when flat and can skip entries. "
        "An idle cash balance earns 0% in this simulation.", "",
        "## Selection rules", "",
        f"- A volatile bar has ATR divided by close at least {VOLATILITY_MULTIPLE} times its median "
        f"over the preceding {WINDOW} bars. This rule takes priority.",
        f"- Otherwise ADX of at least {TREND_ADX} and the direction of EMA 20 relative to EMA 50 "
        "determine uptrend or downtrend. Other bars are classified as range.",
        "- Each filled trade is attributed to conditions at the prior signal close. "
        "The score is the lower mean net return per trade across training and validation, "
        "measured against the account balance before each trade.",
        f"- Require at least {MIN_TRAIN} training and {MIN_VALIDATION} validation trades per regime "
        "and a positive score. If no profile qualifies, skip that regime.", "",
    ]
    for market, result in results.items():
        policies = result["policies"]
        lines.extend([f"## {market.title()}", "",
                      "| Policy | Holdout return | Drawdown | Trades | Double cost return | Drawdown | Trades |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for key, label in (("baseline", "Baseline"), ("selected", "Fixed selection"), ("regime", "By regime")):
            if key != "regime":
                label += f" · `{policies[key]}`" if policies[key] else " · no entries"
            cells = [label]
            for period in ("holdout", "double_cost"):
                stats = result["tests"][key][period]
                cells.extend([f"{stats['return']:+.2%}", f"{stats['drawdown']:.2%}", str(stats["trades"])])
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", "The candidate columns show the best score among profiles meeting the trade counts, "
                      "including rejected candidates. A dash means no profile met both counts.", "",
                      "| Regime | Best candidate | Training mean (trades) | Validation mean (trades) | Decision | Holdout trades |",
                      "|---|---|---:|---:|---|---:|"])
        for regime, name in policies["regime"].items():
            scores = regime_scores(result["fit"], regime)
            candidate = max(scores, key=scores.get) if scores else None
            cells = [regime.title(), f"`{candidate}`" if candidate else "—"]
            for period in ("train", "validation"):
                if candidate:
                    stats = result["fit"][candidate][period]["regimes"][regime]
                    cells.append(f"{stats['mean']:+.3%} ({stats['count']})")
                else:
                    cells.append("—")
            cells.append("Use" if name else "Skip")
            cells.append(str(result["tests"]["regime"]["holdout"]["by_regime"][regime]))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    bundled = settings.get("DATA_SOURCE") == "bundled"
    limits = "Sparse trades and changing costs"
    if bundled and "spot" in results:
        limits = "Sparse trades, changing costs and the missing spot candle"
    lines.extend(["## Interpretation limits", "",
                  "This is a retrospective study of one pair. "
                  + ("Earlier analyses saw aggregate results for these dates. " if bundled else "")
                  + "The holdout was excluded from fitting, but repeated evaluation can still "
                  f"bias conclusions. {limits} limit "
                  "generalization. Regime counts depend on which earlier trades occupied the position. "
                  "No policy is promoted to testnet."])
    return "\n".join(lines) + "\n"


def run_research(config, workers=2):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = study(config, pool.map)
    text = report(config, results)
    if config["BACKTEST"].get("SAVE_RESULTS"):
        save_experiment(config, "regimes", list(results), results, text)
    return text


if __name__ == "__main__":
    study_cli(run_research, __doc__)
