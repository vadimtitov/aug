"""Write the next migration from the command line, against ``DATABASE_URL``.

    python -m aug.storage migration -m "message"

Brings the database to the newest migration first, then autogenerates the next one
from how it differs from ``schema.py``. ``make migration m="..."`` calls this. Applying
migrations needs no command: AUG migrates at boot.
"""

import argparse
import asyncio
import logging

from aug.config import get_settings
from aug.storage.database import Database


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m aug.storage")
    commands = parser.add_subparsers(dest="command", required=True)
    migration = commands.add_parser("migration", help="autogenerate the next migration")
    migration.add_argument("-m", "--message", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    asyncio.run(_write_migration(args.message))


async def _write_migration(message: str) -> None:
    database = Database(get_settings().DATABASE_URL)
    try:
        await database.wait_until_ready(max_wait=10)
        await database.migrate()
        path = await database.make_migration(message)
        print(f"Wrote {path} — review it, then commit.")
    finally:
        await database.dispose()


if __name__ == "__main__":
    main()
