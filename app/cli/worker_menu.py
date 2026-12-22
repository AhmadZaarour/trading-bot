"""Inspect the same resolved worker settings that the threader uses."""

from cli.prompts import choose, confirm, percent, percentage_points
from cli.strategy_menu import describe
from config.workers import INTERVALS
from strategy.profiles import registry


def worker_label(symbol, worker):
    return (f"{symbol:<13} {worker.profile:<18} {worker.interval:<5} "
            f"Risk {percentage_points(worker.risk_per_trade)}%   Lookback {worker.lookback}")


def show_workers(settings):
    print("\nFutures testnet workers")
    profiles = {}
    for symbol, worker in settings.worker_plan().items():
        print(" ", worker_label(symbol, worker))
        profiles[worker.profile] = worker.factory
    for name, profile in profiles.items():
        print(f"  {name}  {describe(profile)}")


def edit_worker(editor, symbol):
    while True:
        settings = editor.current
        worker = settings.worker_plan()[symbol]
        overrides = dict(settings.futures_workers).get(symbol)
        keys = overrides.to_dict() if overrides else {}
        labels = [
            f"Strategy profile   {worker.profile}",
            f"Interval           {worker.interval}",
            f"Risk per trade     {percentage_points(worker.risk_per_trade)}%",
        ]
        fields = ("profile", "interval", "risk_per_trade")
        for i, key in enumerate(fields):
            if key not in keys:
                labels[i] += " (inherited)"
        choice = choose(f"{symbol} · futures testnet", labels + ["Clear all overrides"])
        if not choice:
            return
        if choice == 4:
            if confirm(f"Use global settings for {symbol}?"):
                editor.change({"futures_workers": {symbol: None}})
            continue
        if choice == 1:
            profiles = list(registry(settings.custom_profiles)["futures"])
            selected = choose("Futures profile", ["Inherit global profile", *profiles])
            if not selected:
                continue
            value = None if selected == 1 else profiles[selected - 2]
        else:
            if choice == 2:
                print("Available intervals", ", ".join(INTERVALS))
                prompt = "Interval"
            else:
                prompt = f"Risk in % (maximum {percentage_points(settings.RISK.RISK_PER_TRADE)}%)"
            raw = input(f"{prompt}, 'inherit' or Enter to cancel > ").strip()
            if not raw:
                continue
            try:
                if raw.lower() == "inherit":
                    value = None
                else:
                    value = raw if choice == 2 else percent(raw)
            except (ValueError, ArithmeticError):
                print("Enter a percentage such as 0.5.")
                continue
        editor.change({"futures_workers": {symbol: {fields[choice - 1]: value}}})


def worker_menu(editor):
    while True:
        plan = editor.current.worker_plan()
        labels = [worker_label(symbol, worker) for symbol, worker in plan.items()]
        choice = choose("Futures testnet workers", labels)
        if not choice:
            return
        edit_worker(editor, editor.current.SYMBOL[choice - 1])
