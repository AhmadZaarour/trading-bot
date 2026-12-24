"""Run with python -m paper from app/. This entry point never starts testnet trading."""

import argparse
from contextlib import closing
from datetime import date
from pathlib import Path

from backtest.exits import POLICIES
from config.settings import SettingsManager
from paper import feed, journal, reports, session
from paper.account import plan
from strategy.families import FAMILIES


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local paper accounts · simulated fills only")
    parser.add_argument("--db", type=Path, default=journal.DEFAULT_DB)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("accounts")
    for action in ("run", "resume", "history", "report"):
        sub = commands.add_parser(action)
        sub.add_argument("--account", required=True)
        if action in ("run", "resume"):
            sub.add_argument("--once", action="store_true", help="Process a single snapshot and exit")
        if action == "run":
            sub.add_argument("--market", choices=("spot", "futures"), required=True)
            sub.add_argument("--symbol")
            sub.add_argument("--family", choices=FAMILIES)
            sub.add_argument("--exit", choices=POLICIES)
            sub.add_argument("--balance", type=float)
            sub.add_argument("--overrides", type=Path)
        if action == "report":
            sub.add_argument("--period", choices=("daily", "weekly"), default="daily")
            sub.add_argument("--date", type=date.fromisoformat, help="UTC YYYY-MM-DD in the desired period")
            sub.add_argument("--output", type=Path, help="Save a new Markdown file")
    args = parser.parse_args(argv)
    try:
        with closing(journal.connect(args.db)) as db:
            if args.action == "accounts":
                for state in db.execute("SELECT * FROM accounts ORDER BY name"):
                    print(reports.status(state))
            elif args.action == "history":
                print(reports.history(db, args.account))
            elif args.action == "report":
                text = reports.report(db, args.account, args.date or feed.utc_now().date(), args.period)
                if args.output:
                    with args.output.open("x", encoding="utf-8") as output:
                        print(text, file=output)
                print(text)
            else:
                if args.action == "run":
                    config = plan(SettingsManager().load(args.overrides), args.market, args.symbol,
                                  args.family, args.exit, args.balance)
                else:
                    config = session.saved_config(db, args.account)
                session.run(db, args.account, config, args.once)
    except KeyboardInterrupt:
        print("Paper session stopped. Last committed snapshot retained.")
    except session.ERRORS as exc:
        parser.exit(1, f"Paper command failed. {exc}\n")


if __name__ == "__main__":
    main()
