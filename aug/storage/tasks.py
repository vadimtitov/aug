"""Scheduled tasks: the authoritative store of every task definition (``scheduled_tasks``).

The scheduler loads its jobs from here and re-reads them every 30 seconds, so a
change made through the agent's tools is picked up without a restart. When and how a
task fires (triggers, delivery) lives outside storage: ``aug/utils/tasks.py``,
``aug/utils/scheduler.py``, ``aug/core/dispatch.py``.

Task ids are UUID strings. An id that is not a UUID raises ``ValueError``, as the
database driver did before these queries moved here.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from aug.storage import schema
from aug.storage.database import get_database
from aug.storage.timestamps import now, utc, utc_or_none

ScheduleType = Literal["cron", "interval", "date"]
PushType = Literal["forward", "agent", "agent_isolated", "inject"]

# The columns update() may change.
_UPDATABLE = frozenset(
    {"name", "message", "schedule_type", "schedule_params", "enabled", "thread_id", "push_type"}
)


class TaskNameTaken(ValueError):
    """Another task already has this name (names are unique)."""


@dataclass(frozen=True)
class ScheduledTask:
    """A persistent task that fires an agent message on a schedule.

    Attributes:
        id:              UUID primary key, as a string.
        name:            Short unique human-readable identifier (e.g. ``"morning-news"``).
        interface:       Delivery interface, e.g. ``"telegram"``.
        thread_id:       Target thread — ``"default"``, or a specific thread ID such as
                         ``"tg-12345-topic-67"``.
        message:         Prompt text injected as a user message when the task fires.
        schedule_type:   One of ``"cron"``, ``"interval"``, or ``"date"``.
        schedule_params: APScheduler trigger kwargs.
                         Cron example: ``{"hour": 10, "minute": 0, "timezone": "Europe/Berlin"}``.
                         Interval example: ``{"minutes": 30}``.
                         Date example: ``{"run_date": "2026-06-01T09:00:00+00:00"}``.
        enabled:         Whether the task is currently active — a user-facing switch,
                         not a lifecycle state.
        fired_at:        When a one-shot ("date") task reached its terminal state:
                         delivered, or found to be past its moment.  ``None`` while it
                         is still pending.  Never set for cron/interval tasks, which
                         have no end.  The reconciler schedules only rows where this
                         is ``None``, so a finished task can never be resurrected.
        push_type:       How it is delivered: ``"agent"``, ``"forward"``, ``"inject"``
                         or ``"agent_isolated"``.
        created_at:      UTC creation timestamp.
    """

    id: str
    name: str
    interface: str
    thread_id: str
    message: str
    schedule_type: ScheduleType
    schedule_params: dict
    enabled: bool
    fired_at: datetime | None
    push_type: str
    created_at: datetime


async def create(
    *,
    name: str,
    interface: str,
    thread_id: str,
    message: str,
    schedule_type: ScheduleType,
    schedule_params: dict,
    push_type: str = "agent",
) -> str:
    """Insert a new task and return its id. Raises TaskNameTaken if the name is in use."""
    task_id = uuid.uuid4()
    row = schema.ScheduledTask(
        id=task_id,
        name=name,
        interface=interface,
        thread_id=thread_id,
        message=message,
        schedule_type=schedule_type,
        schedule_params=schedule_params,
        push_type=push_type,
    )
    try:
        async with get_database().session() as session, session.begin():
            session.add(row)
    except IntegrityError as exc:
        if _is_name_taken(exc):
            raise TaskNameTaken(f"A task named {name!r} already exists.") from exc
        raise
    return str(task_id)


async def get(task_id: str) -> ScheduledTask | None:
    """The task with ``task_id``, or ``None`` if there is none."""
    return await _one(schema.ScheduledTask.id == _uuid(task_id))


async def get_by_name(name: str) -> ScheduledTask | None:
    """The task called ``name``, or ``None`` if there is none."""
    return await _one(schema.ScheduledTask.name == name)


async def list_all() -> list[ScheduledTask]:
    """Every task, oldest first."""
    async with get_database().session() as session:
        rows = await session.scalars(
            sa.select(schema.ScheduledTask).order_by(schema.ScheduledTask.created_at)
        )
        return [_record(row) for row in rows]


async def update(task_id: str, **fields: Any) -> bool:
    """Change some of a task's columns (``name``, ``message``, ``schedule_type``,
    ``schedule_params``, ``enabled``, ``thread_id``, ``push_type``).

    A new schedule (``schedule_type`` or ``schedule_params``) clears ``fired_at``:
    it gives the task a new run, which the reconciler would otherwise ignore.

    Returns ``True`` if the task was found and updated, ``False`` if it was not found
    or no fields were given. Raises ValueError for a field outside that list, and
    TaskNameTaken for a ``name`` another task has.
    """
    invalid = set(fields) - _UPDATABLE
    if invalid:
        raise ValueError(f"Cannot update fields: {sorted(invalid)}")
    if not fields:
        return False

    values = dict(fields)
    if "schedule_params" in fields or "schedule_type" in fields:
        values["fired_at"] = None
    statement = (
        sa.update(schema.ScheduledTask)
        .where(schema.ScheduledTask.id == _uuid(task_id))
        .values(values)
        .returning(schema.ScheduledTask.id)
    )
    try:
        return await _changed_one(statement)
    except IntegrityError as exc:
        if _is_name_taken(exc):
            raise TaskNameTaken(f"A task named {fields.get('name')!r} already exists.") from exc
        raise


async def mark_fired(task_id: str) -> bool:
    """Stamp a one-shot task as finished so it is never scheduled again.

    Set when the task is delivered, or when the reconciler finds one whose moment
    has passed unfired.  Deliberately separate from ``enabled``: that switch says
    what the user wants, this column says what has already happened, and
    overloading one for the other loses the difference.

    Returns ``True`` if the task was found and stamped, ``False`` if not found.
    """
    statement = (
        sa.update(schema.ScheduledTask)
        .where(schema.ScheduledTask.id == _uuid(task_id))
        .values(fired_at=now())
        .returning(schema.ScheduledTask.id)
    )
    return await _changed_one(statement)


async def delete(task_id: str) -> bool:
    """Delete a task. ``True`` if it existed, ``False`` if not found."""
    statement = (
        sa.delete(schema.ScheduledTask)
        .where(schema.ScheduledTask.id == _uuid(task_id))
        .returning(schema.ScheduledTask.id)
    )
    return await _changed_one(statement)


async def _one(condition) -> ScheduledTask | None:
    async with get_database().session() as session:
        row = await session.scalar(sa.select(schema.ScheduledTask).where(condition))
        return _record(row) if row is not None else None


async def _changed_one(statement) -> bool:
    """Run an UPDATE/DELETE … RETURNING id in its own transaction: did it hit a row?"""
    async with get_database().session() as session, session.begin():
        result = await session.execute(statement, execution_options={"synchronize_session": False})
        return result.first() is not None


def _is_name_taken(exc: IntegrityError) -> bool:
    """Whether ``exc`` is the unique constraint on ``name`` (PostgreSQL / SQLite wording)."""
    message = str(exc.orig)
    return "scheduled_tasks_name_key" in message or "scheduled_tasks.name" in message


def _uuid(task_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(task_id)
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"Invalid task id {task_id!r}: not a UUID") from exc


def _record(row: schema.ScheduledTask) -> ScheduledTask:
    return ScheduledTask(
        id=str(row.id),
        name=row.name,
        interface=row.interface,
        thread_id=row.thread_id,
        message=row.message,
        schedule_type=row.schedule_type,  # type: ignore[arg-type]
        schedule_params=dict(row.schedule_params) if row.schedule_params else {},
        enabled=row.enabled,
        fired_at=utc_or_none(row.fired_at),
        push_type=row.push_type,
        created_at=utc(row.created_at),
    )
