"""Locations and service state: the last runtime state moves from data/state.json into
the database.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-10

Adds ``conversations.location_run_at`` and ``conversations.location_throttle_seconds``,
creates ``locations`` and ``service_state`` (each only where missing), then imports
``DATA_DIR/state.json``:

- ``jobs.<name>`` (ISO time a background job last finished) → ``service_state``
  ``job:<name>`` = ``{"finished_at": iso}``; a file without ``jobs`` gets them from the
  legacy ``consolidation.last_light_run`` / ``last_deep_run`` (``dream_light`` /
  ``dream_deep``), as the old state model did;
- ``locations.<conversation>.users.<user>`` → a ``locations`` row; its unix-time floats
  become UTC datetimes, ``reported_at`` and ``live_until`` 0 (unknown / not live)
  ``NULL``;
- ``locations.<conversation>.last_run_at`` / ``throttle_seconds`` → that conversation's
  ``conversations`` row (``location_run_at``; 0 → ``NULL``; ``location_throttle_seconds``,
  the default 300 → ``NULL``), merged into a row that exists, else a new row whose
  interface comes from the id's prefix as in 0002 (only when there is something to
  store);
- ``mcp.operations`` → ``mcp_operation:<id>``, in list order (``created_at`` a
  microsecond apart, which ``service_state.entries`` lists by); a later duplicate id is
  skipped with a warning;
- ``mcp.install_plans.<thread_id>`` → ``mcp_install_plan:<thread_id>``;
- ``claude_login.issued_at`` → ``claude_login`` = ``{"issued_at": iso}``.

Each part is read as the old state model read it — its pydantic models, copied below
(lax, JSON input, unknown keys ignored), applied one entry at a time. Where the old
model would have rejected a value, and with it the whole file (every read of the state
then failed), only that entry is skipped, with a warning naming it: the rest of the
file is still worth keeping. An entry that model accepted but that cannot be stored
(a timestamp out of range, a non-finite coordinate) is skipped with a warning too.
Empty job and login times meant "never" and import as nothing. Every string is made
storable first, as ``aug.storage.storable`` makes it (a frozen copy, as in 0003): NUL
and lone surrogates (which the old writer could write, though its loader then refused
the whole file) become U+FFFD, non-finite floats their names.

A missing file imports nothing; so does a blank one (the old loader read it as empty),
with a warning. A file that cannot be read, or is not valid JSON (the old loader
failed on it, as 0002 did), fails the migration naming it.

Rerun-safe: a key, a location or a throttle column the database already holds is left
as it is. One transaction, on SQLite too: a failure rolls everything back. The file is
only read, never changed; it is removed by hand (docs/design/storage.md).

``downgrade()`` (development only) drops both tables and both columns; it never
touches the file.
"""

import json
import logging
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import pydantic
import sqlalchemy as sa
from alembic import op
from pydantic import BaseModel, ConfigDict
from sqlalchemy.dialects import postgresql

from aug.utils import data

revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

logger = logging.getLogger("aug.storage.migrations.0004")

_STATE_FILE = "state.json"
_DEFAULT_THROTTLE_SECONDS = 300
# The legacy consolidation keys and the jobs they became.
_LEGACY_JOBS = {"last_light_run": "dream_light", "last_deep_run": "dream_deep"}
# NUL, and any surrogate code point: in a Python str that is always a lone one.
_UNSTORABLE = re.compile("[\x00\ud800-\udfff]")
# The location_throttle_seconds column's range (PostgreSQL ``integer``).
_INT_MIN, _INT_MAX = -(2**31), 2**31 - 1

_TIMESTAMP = sa.DateTime(timezone=True)
_JSON = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")

_conversations = sa.table(
    "conversations",
    sa.column("conversation_id", sa.Text()),
    sa.column("interface", sa.Text()),
    sa.column("agent_version", sa.Text()),
    sa.column("session", sa.Integer()),
    sa.column("created_at", _TIMESTAMP),
    sa.column("updated_at", _TIMESTAMP),
    sa.column("location_run_at", _TIMESTAMP),
    sa.column("location_throttle_seconds", sa.Integer()),
)
_locations = sa.table(
    "locations",
    sa.column("conversation_id", sa.Text()),
    sa.column("user_id", sa.Text()),
    sa.column("latitude", sa.Double()),
    sa.column("longitude", sa.Double()),
    sa.column("updated_at", _TIMESTAMP),
    sa.column("reported_at", _TIMESTAMP),
    sa.column("live_until", _TIMESTAMP),
)
_service_state = sa.table(
    "service_state",
    sa.column("key", sa.Text()),
    sa.column("value", _JSON),
    sa.column("created_at", _TIMESTAMP),
    sa.column("updated_at", _TIMESTAMP),
)


# ── the old state model's parts, as aug/utils/state.py declared them ────────────────


class _LiveLocation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    latitude: float = 0.0
    longitude: float = 0.0
    updated_at: float = 0.0
    reported_at: float = 0.0
    live_until: float = 0.0


class _ConversationLocations(BaseModel):
    """Without ``users``: each user is validated on its own."""

    model_config = ConfigDict(extra="ignore")

    last_run_at: float = 0.0
    throttle_seconds: int = _DEFAULT_THROTTLE_SECONDS


class _McpOperation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    action: Literal["install", "remove"]
    server_name: str
    state: Literal["saved", "restart_pending", "active", "failed"]
    detail: str = ""
    created_at: float = 0.0
    interface: str = ""
    thread_id: str = ""


class _McpCredentialBinding(BaseModel):
    model_config = ConfigDict(extra="ignore")

    target_name: str
    secret_name: str
    bound: bool


class _McpInstallPlan(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    thread_id: str
    search_index: int
    server_name: str
    slug: str
    version: str
    transport: Literal["stdio", "http"]
    command: str = ""
    args: list[str] = []
    url: str = ""
    credentials: list[_McpCredentialBinding] = []
    literal_inputs: dict[str, str] = {}
    created_at: float = 0.0


class _ClaudeLogin(BaseModel):
    issued_at: str = ""


_JOB_TIMES = pydantic.TypeAdapter(dict[str, str])


@dataclass
class _Import:
    """What the file holds, ready to insert."""

    state: list[tuple[str, dict[str, Any]]] = field(default_factory=list)  # in order
    locations: list[dict[str, Any]] = field(default_factory=list)
    # conversation id → its non-default throttle columns
    throttles: dict[str, dict[str, Any]] = field(default_factory=dict)


def upgrade() -> None:
    # Read the file before changing anything: one that can't be read fails here.
    document = _read_state()

    connection = op.get_bind()
    inspector = sa.inspect(connection)
    tables = set(inspector.get_table_names())
    columns = {column["name"] for column in inspector.get_columns("conversations")}
    if "location_run_at" not in columns:
        op.add_column("conversations", sa.Column("location_run_at", _TIMESTAMP, nullable=True))
    if "location_throttle_seconds" not in columns:
        op.add_column(
            "conversations", sa.Column("location_throttle_seconds", sa.Integer(), nullable=True)
        )
    if "locations" not in tables:
        op.create_table(
            "locations",
            sa.Column("conversation_id", sa.Text(), nullable=False),
            sa.Column("user_id", sa.Text(), nullable=False),
            sa.Column("latitude", sa.Double(), nullable=False),
            sa.Column("longitude", sa.Double(), nullable=False),
            sa.Column("updated_at", _TIMESTAMP, nullable=False),
            sa.Column("reported_at", _TIMESTAMP, nullable=True),
            sa.Column("live_until", _TIMESTAMP, nullable=True),
            sa.PrimaryKeyConstraint("conversation_id", "user_id", name="locations_pkey"),
        )
    if "service_state" not in tables:
        op.create_table(
            "service_state",
            sa.Column("key", sa.Text(), nullable=False),
            sa.Column("value", _JSON, nullable=False),
            sa.Column("created_at", _TIMESTAMP, nullable=False),
            sa.Column("updated_at", _TIMESTAMP, nullable=False),
            sa.PrimaryKeyConstraint("key", name="service_state_pkey"),
        )

    if document is None:
        return
    if not isinstance(document, dict):
        logger.warning("%s is not a JSON object — nothing imported", _path())
        return

    # Made storable first: pydantic's JSON parser refuses a lone surrogate.
    document = _storable(document)
    found = _Import()
    _parse_jobs(document, found)
    _parse_locations(document, found)
    _parse_mcp(document, found)
    _parse_login(document, found)

    now = datetime.now(UTC)
    keys = _insert_state(connection, found.state, now)
    places = _insert_locations(connection, found.locations)
    throttles = _merge_throttles(connection, found.throttles, now)
    logger.info(
        "Imported %d service state item(s) (%s), %d location(s) and %d location"
        " throttle(s) from %s",
        len(keys),
        _kinds(keys),
        places,
        throttles,
        _path(),
    )


def downgrade() -> None:
    op.drop_table("service_state")
    op.drop_table("locations")
    with op.batch_alter_table("conversations") as batch:
        batch.drop_column("location_throttle_seconds")
        batch.drop_column("location_run_at")


# ── reading the file ────────────────────────────────────────────────────────────────


def _read_state() -> Any:
    """The parsed contents of state.json; ``None`` if it is missing, or blank (with a
    warning). A file that can't be read or isn't valid JSON fails the migration."""
    path = _path()
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise RuntimeError(
            f"{path} cannot be read ({exc}); fix its permissions, then start AUG again"
        ) from exc
    try:
        text = raw.decode("utf-8")
        if not text.strip():
            logger.warning("%s is blank — nothing imported from it", path)
            return None
        return json.loads(text)
    except ValueError as exc:  # not UTF-8, not JSON, or an integer past the digit limit
        raise RuntimeError(
            f"{path} is not valid JSON ({exc}); fix or remove it, then start AUG again"
        ) from exc


def _parse_jobs(document: dict[str, Any], found: _Import) -> None:
    if "jobs" in document:
        jobs, where = document["jobs"], "jobs"
    else:
        legacy = document.get("consolidation") or {}
        if not isinstance(legacy, dict):
            _skip("consolidation", "is not an object")
            return
        jobs = {_LEGACY_JOBS[k]: v for k, v in legacy.items() if k in _LEGACY_JOBS and v}
        where = "consolidation"
    if not isinstance(jobs, dict):
        _skip(where, "is not an object")
        return
    for name, value in jobs.items():
        if not _valid(_JOB_TIMES, {name: value}):
            _skip(f"{where} → {name}", "is not an ISO time")
            continue
        if not value:
            continue  # never ran
        finished = _iso(value)
        if finished is None:
            _skip(f"{where} → {name}", "is not an ISO time in UTC's range")
            continue
        found.state.append((f"job:{name}", {"finished_at": finished}))


def _parse_locations(document: dict[str, Any], found: _Import) -> None:
    conversations = document.get("locations")
    if conversations is None:
        return
    if not isinstance(conversations, dict):
        _skip("locations", "is not an object")
        return
    for conversation_id, entry in conversations.items():
        where = f"locations.{conversation_id}"
        if not isinstance(entry, dict):
            _skip(where, "is not an object")
            continue
        key = _storable(conversation_id)
        users = entry.get("users", {})
        if not isinstance(users, dict):
            _skip(f"{where}.users", "is not an object")
            users = {}
        for user_id, fields in users.items():
            row = _location_row(key, user_id, fields, f"{where}.users.{user_id}")
            if row is not None:
                found.locations.append(row)
        throttle: dict[str, Any] = {}
        for name, column in (
            ("last_run_at", "location_run_at"),
            ("throttle_seconds", "location_throttle_seconds"),
        ):
            if name not in entry:
                continue
            value = _field(_ConversationLocations, name, entry[name])
            if value is None:
                _skip(f"{where}.{name}", "is not a number")
                continue
            if name == "last_run_at":
                if value:
                    stamp = _from_unix(value)
                    if stamp is None:
                        _skip(f"{where}.{name}", "is not a time")
                        continue
                    throttle[column] = stamp
            elif value != _DEFAULT_THROTTLE_SECONDS:
                if not _INT_MIN <= value <= _INT_MAX:
                    _skip(f"{where}.{name}", "is out of range")
                    continue
                throttle[column] = value
        if throttle:
            found.throttles[key] = throttle


def _location_row(
    conversation_id: str, user_id: str, fields: Any, where: str
) -> dict[str, Any] | None:
    try:
        location = _LiveLocation.model_validate_json(json.dumps(fields))
    except (pydantic.ValidationError, ValueError):
        _skip(where, "is not a location")
        return None
    if not (math.isfinite(location.latitude) and math.isfinite(location.longitude)):
        _skip(where, "has no finite coordinates")
        return None
    stamps = {}
    for name in ("updated_at", "reported_at", "live_until"):
        value = getattr(location, name)
        if not value and name != "updated_at":
            stamps[name] = None  # 0: unknown / not live
            continue
        stamps[name] = _from_unix(value)
        if stamps[name] is None:
            _skip(f"{where}.{name}", "is not a time")
            return None
    return {
        "conversation_id": conversation_id,
        "user_id": _storable(user_id),
        "latitude": location.latitude,
        "longitude": location.longitude,
        **stamps,
    }


def _parse_mcp(document: dict[str, Any], found: _Import) -> None:
    mcp = document.get("mcp")
    if mcp is None:
        return
    if not isinstance(mcp, dict):
        _skip("mcp", "is not an object")
        return
    operations = mcp.get("operations", [])
    if not isinstance(operations, list):
        _skip("mcp.operations", "is not a list")
        operations = []
    seen: set[str] = set()
    for number, entry in enumerate(operations):
        where = f"mcp.operations[{number}]"
        try:
            operation = _McpOperation.model_validate_json(json.dumps(entry))
        except (pydantic.ValidationError, ValueError):
            _skip(where, "is not an MCP operation")
            continue
        if operation.id in seen:
            _skip(where, f"repeats operation id {operation.id!r}")
            continue
        seen.add(operation.id)
        found.state.append((f"mcp_operation:{operation.id}", operation.model_dump(mode="json")))

    plans = mcp.get("install_plans", {})
    if not isinstance(plans, dict):
        _skip("mcp.install_plans", "is not an object")
        plans = {}
    for thread_id, entry in plans.items():
        try:
            plan = _McpInstallPlan.model_validate_json(json.dumps(entry))
        except (pydantic.ValidationError, ValueError):
            _skip(f"mcp.install_plans.{thread_id}", "is not an install plan")
            continue
        found.state.append((f"mcp_install_plan:{thread_id}", plan.model_dump(mode="json")))


def _parse_login(document: dict[str, Any], found: _Import) -> None:
    if "claude_login" not in document:
        return
    try:
        login = _ClaudeLogin.model_validate_json(json.dumps(document["claude_login"]))
    except (pydantic.ValidationError, ValueError):
        _skip("claude_login", "is not a login record")
        return
    if not login.issued_at:
        return  # no login made through AUG
    issued = _iso(login.issued_at)
    if issued is None:
        _skip("claude_login.issued_at", "is not an ISO time in UTC's range")
        return
    found.state.append(("claude_login", {"issued_at": issued}))


# ── writing the rows ────────────────────────────────────────────────────────────────


def _insert_state(
    connection: sa.Connection, items: list[tuple[str, dict[str, Any]]], now: datetime
) -> list[str]:
    """Insert every item whose key has no row yet, stamped a microsecond apart in the
    file's order. Returns the keys inserted."""
    present = set(connection.scalars(sa.select(_service_state.c.key)))
    rows = []
    for key, value in items:
        key = _storable(key)
        if key in present:
            continue
        present.add(key)
        stamp = now + timedelta(microseconds=len(rows))
        rows.append(
            {"key": key, "value": _storable(value), "created_at": stamp, "updated_at": stamp}
        )
    if rows:
        connection.execute(_service_state.insert(), rows)
    return [row["key"] for row in rows]


def _insert_locations(connection: sa.Connection, rows: list[dict[str, Any]]) -> int:
    present = set(
        tuple(row)
        for row in connection.execute(sa.select(_locations.c.conversation_id, _locations.c.user_id))
    )
    new = []
    for row in rows:
        key = (row["conversation_id"], row["user_id"])
        if key not in present:
            present.add(key)
            new.append(row)
    if new:
        connection.execute(_locations.insert(), new)
    return len(new)


def _merge_throttles(
    connection: sa.Connection, throttles: dict[str, dict[str, Any]], now: datetime
) -> int:
    """Set each conversation's throttle columns where its row has them ``NULL``; create
    the row where it has none. Returns how many conversations got a value."""
    existing = {
        row.conversation_id: row
        for row in connection.execute(
            sa.select(
                _conversations.c.conversation_id,
                _conversations.c.location_run_at,
                _conversations.c.location_throttle_seconds,
            ).where(_conversations.c.conversation_id.in_(list(throttles)))
        )
    }
    merged = 0
    new = []
    for conversation_id, columns in throttles.items():
        row = existing.get(conversation_id)
        if row is None:
            new.append(
                {
                    "conversation_id": conversation_id,
                    "interface": _interface_of(conversation_id),
                    "agent_version": None,
                    "session": 0,
                    "created_at": now,
                    "updated_at": now,
                    "location_run_at": None,
                    "location_throttle_seconds": None,
                    **columns,
                }
            )
            continue
        missing = {name: value for name, value in columns.items() if getattr(row, name) is None}
        if missing:
            connection.execute(
                sa.update(_conversations)
                .where(_conversations.c.conversation_id == conversation_id)
                .values(**missing)
            )
            merged += 1
    if new:
        connection.execute(_conversations.insert(), new)
    return merged + len(new)


# ── helpers ─────────────────────────────────────────────────────────────────────────


def _path() -> Path:
    return data.DATA_DIR / _STATE_FILE


def _skip(where: str, why: str) -> None:
    logger.warning("%s: %s %s — skipped", _path(), where, why)


def _valid(adapter: pydantic.TypeAdapter[Any], value: Any) -> bool:
    try:
        adapter.validate_json(json.dumps(value))
    except (pydantic.ValidationError, ValueError):
        return False
    return True


def _field(model: type[BaseModel], name: str, value: Any) -> Any:
    """``value`` as ``model``'s field ``name`` reads it, or ``None`` if it rejects it."""
    try:
        return getattr(model.model_validate_json(json.dumps({name: value})), name)
    except (pydantic.ValidationError, ValueError):
        return None


def _iso(value: str) -> str | None:
    """``value`` as an aware UTC ISO time (a naive one taken as UTC), or ``None`` if it
    is not one or has none: ``0001-01-01T00:00:00+01:00`` parses, but is before the
    first UTC time a datetime holds (OverflowError)."""
    try:
        stamp = datetime.fromisoformat(value)
        stamp = stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)
    except (ValueError, OverflowError):
        return None
    return stamp.isoformat()


def _from_unix(value: float) -> datetime | None:
    """A unix time as an aware UTC datetime, or ``None`` if it is not one."""
    try:
        return datetime.fromtimestamp(value, UTC)
    except (ValueError, OverflowError, OSError):
        return None


def _kinds(keys: list[str]) -> str:
    """``2 job, 1 mcp_operation …``: the imported keys counted by kind."""
    counts: dict[str, int] = {}
    for key in keys:
        kind = key.split(":", 1)[0]
        counts[kind] = counts.get(kind, 0) + 1
    return ", ".join(f"{count} {kind}" for kind, count in counts.items()) or "none"


def _interface_of(conversation_id: str) -> str:
    """As 0002 assigns it."""
    if conversation_id.startswith("tg-"):
        return "telegram"
    if conversation_id.startswith("rest-"):
        return "rest_api"
    logger.warning(
        "Conversation %s belongs to no known interface — imported as 'unknown'", conversation_id
    )
    return "unknown"


def _storable(value: Any) -> Any:
    """``value`` with every string, keys included, cleared of NUL and lone surrogates
    (U+FFFD instead), and non-finite floats as their names."""
    if isinstance(value, str):
        return _UNSTORABLE.sub("�", value)
    if isinstance(value, dict):
        return {_storable(key): _storable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_storable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return json.dumps(value)
    return value
