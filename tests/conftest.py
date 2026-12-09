"""Test configuration — set required env vars before any aug module is imported."""

import asyncio
import os
import shlex
import shutil
from collections.abc import AsyncIterator
from pathlib import Path

import pytest

# These must be set at module level (before pytest collects tests) so that
# aug.config.Settings() can be instantiated without a real .env file.
os.environ.setdefault("API_KEY", "test-api-key")
os.environ.setdefault("LLM_API_KEY", "test-llm-key")
os.environ.setdefault("LLM_BASE_URL", "http://localhost:4000")
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")
os.environ.setdefault("BASE_URL", "https://aug.test")
os.environ.setdefault("OAUTH_ENCRYPTION_KEY", "A" * 43 + "=")  # 32 zero-ish bytes, base64


# aug imports only after the env vars above are set.
from aug.core.harness import Address, ToolContext, TurnContext
from aug.storage import Database
from aug.storage import database as database_module
from aug.utils.storage import file_store


@pytest.fixture(autouse=True)
def _workspace_files(tmp_path, monkeypatch):
    """Every test stores its files in its own tmp dir, never under /app/data."""
    monkeypatch.setattr(file_store, "root", tmp_path / "files")


@pytest.fixture(scope="session")
def _migrated_sqlite(tmp_path_factory) -> Path:
    """A SQLite database at the newest migration, built once; each test gets a copy."""
    path = tmp_path_factory.mktemp("storage") / "template.db"

    async def migrate() -> None:
        database = Database(f"sqlite+aiosqlite:///{path}")
        try:
            await database.migrate()
        finally:
            await database.dispose()

    asyncio.run(migrate())
    return path


@pytest.fixture
async def db(_migrated_sqlite, tmp_path, monkeypatch) -> AsyncIterator[Database]:
    """The process's database for this test: a fresh SQLite file at the newest
    migration, reachable through get_database(); disposed afterwards."""
    path = tmp_path / "aug.db"
    shutil.copyfile(_migrated_sqlite, path)
    database = Database(f"sqlite+aiosqlite:///{path}")
    monkeypatch.setattr(database_module, "_database", database)
    yield database
    await database.dispose()


@pytest.fixture
def sent_files(monkeypatch) -> list:
    """Files AUG's tools send to the user during the test, as FileEmitted events.

    The tools see a running turn's ToolContext, whose emit records into the list.
    """
    sent: list = []

    async def emit(event) -> None:
        sent.append(event)

    ctx = ToolContext(
        context_id="test-context",
        turn=TurnContext(
            reply_to=Address(interface="telegram", conversation_id="c"), attended=True
        ),
        _emit=emit,
    )
    for module in (
        "aug.core.tools.respond_with_file",
        "aug.core.tools.image_gen",
        "aug.core.tools.browser",
    ):
        monkeypatch.setattr(f"{module}.current_tool_context", lambda: ctx)
    return sent


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A workspace of the test's own (tmp/workspace), with the pre-workspace folders at
    tmp/legacy/memory and tmp/legacy/skills.  Returns the workspace root."""
    root = tmp_path / "workspace"
    legacy = tmp_path / "legacy"
    paths = {
        "WORKSPACE_DIR": root,
        "AGENTS_MD": root / "AGENTS.md",
        "MEMORY_DIR": root / "memory",
        "MEMORY_INDEX": root / "memory" / "MEMORY.md",
        "SKILLS_DIR": root / "skills",
    }
    for name, path in paths.items():
        monkeypatch.setattr(f"aug.core.workspace.{name}", path)
    monkeypatch.setattr("aug.core.workspace._LEGACY_MEMORY_DIR", legacy / "memory")
    monkeypatch.setattr("aug.core.workspace._LEGACY_SKILLS_DIR", legacy / "skills")
    monkeypatch.setattr("aug.core.memory.MEMORY_DIR", paths["MEMORY_DIR"])
    monkeypatch.setattr("aug.core.tools.skills.SKILLS_DIR", paths["SKILLS_DIR"])
    monkeypatch.setattr("aug.utils.skills.SKILLS_DIR", paths["SKILLS_DIR"])
    return root


@pytest.fixture
def fake_hushed(tmp_path, monkeypatch) -> Path:
    """A `hushed` on PATH that runs the command it is given (`hushed run -- CMD...`).
    Returns the file it logs each command it runs to, one line each."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "hushed.log"
    script = bin_dir / "hushed"
    script.write_text(f'#!/bin/sh\necho "$*" >> {shlex.quote(str(log))}\nshift 2\nexec "$@"\n')
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log
