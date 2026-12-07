"""Migrations from the command line, against ``DATABASE_URL``.

    python -m aug.storage migrate                 # upgrade to the newest migration
    python -m aug.storage migration -m "message"  # write the next one (autogenerate)

``make migrate`` and ``make migration m="..."`` call these.
"""

import argparse
import asyncio
import logging

from aug.config import get_settings
from aug.storage.database import Database


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aug.storage")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("migrate", help="upgrade the database to the newest migration")
    migration = commands.add_parser("migration", help="autogenerate the next migration")
    migration.add_argument("-m", "--message", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(_run(args.command, args.message if args.command == "migration" else ""))


async def _run(command: str, message: str) -> None:
    database = Database(get_settings().DATABASE_URL)
    try:
        await database.wait_until_ready(max_wait=10)
        if command == "migrate":
            await database.migrate()
        else:
            path = await database.make_migration(message)
            print(f"Wrote {path} — review it, then commit.")
    finally:
        await database.dispose()


if __name__ == "__main__":
    main()
