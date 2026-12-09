"""Write the next migration, against ``DATABASE_URL``. A developer tool, not part of AUG.

Usage: make_migration.py -m "message"   (``make migration m="..."`` calls this)

Brings the database to the newest migration first, then autogenerates the next one
from how it differs from ``schema.py``. Applying migrations needs no command: AUG
migrates at boot.
"""

import argparse
import asyncio
import logging

from aug.config import get_settings
from aug.storage.database import Database


def main() -> None:
    parser = argparse.ArgumentParser(description="Autogenerate the next migration.")
    parser.add_argument("-m", "--message", required=True)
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
