"""Scheduled tasks' triggers: turning a stored schedule into an APScheduler trigger.

The tasks themselves are stored in ``aug.storage.tasks``.
"""

import re
from datetime import datetime

from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger


def make_trigger(schedule_type: str, schedule_params: dict):
    """Build the correct APScheduler trigger from schedule fields."""
    params = schedule_params.copy()
    match schedule_type:
        case "cron":
            return CronTrigger(**params)
        case "interval":
            return IntervalTrigger(**params)
        case "date":
            if "run_date" in params:
                params["run_date"] = normalize_run_date(params["run_date"])
            return DateTrigger(**params)
        case _:
            raise ValueError(f"Unknown schedule_type: {schedule_type!r}")


def normalize_run_date(run_date: str | datetime) -> datetime:
    """Parse a run_date value into a datetime APScheduler can consume.

    Handles PostgreSQL's ``::text`` timestamp format (e.g. ``"2026-05-21 23:38:00+00"``)
    which uses a space separator and a truncated timezone offset lacking the ``:MM`` part
    that APScheduler's own parser requires.
    """
    if isinstance(run_date, datetime):
        return run_date
    # Normalise: space separator → T, +HH (no minutes) → +HH:00
    s = run_date.replace(" ", "T")
    s = re.sub(r"([+-]\d{2})$", r"\1:00", s)
    return datetime.fromisoformat(s)
