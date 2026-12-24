"""Keep paper sessions separate from testnet run selection."""

from contextlib import closing
from datetime import date

from backtest.exits import POLICIES
from cli.prompts import choose
from paper import feed, journal, reports, session
from paper.account import plan
from strategy.families import FAMILIES


def new_config(settings):
    market = choose("Public market data", ["Spot", "Futures"])
    if not market:
        return
    symbol = choose("Pair", settings.SYMBOL)
    if not symbol:
        return
    entry = choose("Entry strategy", ["Configured profile", *FAMILIES])
    if not entry:
        return
    family = policy = None
    if entry > 1:
        family = FAMILIES[entry - 2]
        exit_choice = choose("Exit policy", POLICIES)
        if not exit_choice:
            return
        policy = POLICIES[exit_choice - 1]
    return plan(settings, ("spot", "futures")[market - 1], settings.SYMBOL[symbol - 1], family, policy)


def paper_menu(settings):
    try:
        with closing(journal.connect()) as db:
            while True:
                action = choose("Paper trading · simulated fills only", [
                    "New account", "Resume account", "Signals and trades", "Daily report", "Weekly report"])
                if not action:
                    return
                if action == 1:
                    name = input("New account name > ").strip()
                    if journal.account(db, name):
                        print("Name in use. Choose Resume account.")
                        continue
                    config = new_config(settings)
                    if not config:
                        continue
                else:
                    rows = db.execute("SELECT * FROM accounts ORDER BY name").fetchall()
                    if not rows:
                        print("No saved paper accounts.")
                        continue
                    selection = choose("Accounts", [reports.status(row) for row in rows])
                    if not selection:
                        continue
                    name = rows[selection - 1]["name"]
                    config = session.saved_config(db, name)
                if action == 3:
                    print(reports.history(db, name))
                elif action in (4, 5):
                    raw = input("UTC date YYYY-MM-DD (Enter for today) > ").strip()
                    day = date.fromisoformat(raw) if raw else feed.utc_now().date()
                    print(reports.report(db, name, day, "daily" if action == 4 else "weekly"))
                else:
                    print(f"{name} · {reports.describe(config)} · initial {config['BACKTEST']['INITIAL_BALANCE']} USDT")
                    print(f"Poll every {config['POLL_SECONDS']}s · no exchange orders · Ctrl+C to stop")
                    mode = choose("Start paper trading", ["Continuous", "One snapshot"], "Cancel")
                    if mode:
                        session.run(db, name, config, once=mode == 2)
    except KeyboardInterrupt:
        print("Paper session stopped. Last committed snapshot retained.")
    except session.ERRORS as exc:
        print(f"Paper command failed. {exc}")
