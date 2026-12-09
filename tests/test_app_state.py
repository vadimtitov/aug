"""Tests for aug/utils/state.py — Pydantic-typed runtime state."""

import json
from unittest.mock import patch

from aug.utils.state import AppState, McpOperation, load_state, save_state


def test_load_returns_defaults_when_file_empty():
    with patch("aug.utils.state.read_data_file", return_value=""):
        s = load_state()
    assert s.jobs == {}


def test_load_job_timestamps():
    raw = json.dumps({"jobs": {"dream_light": "2026-04-13T00:24:51+00:00"}})
    with patch("aug.utils.state.read_data_file", return_value=raw):
        s = load_state()
    assert s.jobs == {"dream_light": "2026-04-13T00:24:51+00:00"}


def test_load_ignores_unknown_keys():
    raw = json.dumps({"unknown": {"foo": "bar"}})
    with patch("aug.utils.state.read_data_file", return_value=raw):
        s = load_state()
    assert isinstance(s, AppState)


def test_next_save_drops_the_telegram_session_counters(tmp_path, monkeypatch):
    """Migration 0002 imports ``telegram.chats.*.session`` without writing the file;
    the next save leaves the block out (``extra="ignore"``)."""
    monkeypatch.setattr("aug.utils.data.DATA_DIR", tmp_path)
    (tmp_path / "state.json").write_text(
        json.dumps({"telegram": {"chats": {"123": {"session": 4}}}, "jobs": {"dream_light": "L"}})
    )

    save_state(load_state())

    saved = json.loads((tmp_path / "state.json").read_text())
    assert "telegram" not in saved
    assert saved["jobs"] == {"dream_light": "L"}


def test_load_returns_no_mcp_operations_by_default():
    with patch("aug.utils.state.read_data_file", return_value=""):
        s = load_state()
    assert s.mcp.operations == []


def test_save_round_trips_mcp_operation():
    written: list[str] = []
    s = AppState()
    s.mcp.operations.append(
        McpOperation(
            id="abc123",
            action="install",
            server_name="postgres",
            state="restart_pending",
            created_at=1700000000.0,
        )
    )

    with patch("aug.utils.state.write_data_file", side_effect=lambda _f, d: written.append(d)):
        save_state(s)

    loaded = AppState.model_validate_json(written[0])
    op = loaded.mcp.operations[0]
    assert op.id == "abc123"
    assert op.action == "install"
    assert op.server_name == "postgres"
    assert op.state == "restart_pending"


def test_save_writes_to_state_file():
    filename_used: list[str] = []
    s = AppState()

    with patch(
        "aug.utils.state.write_data_file",
        side_effect=lambda f, _d: filename_used.append(f),
    ):
        save_state(s)

    assert filename_used == ["state.json"]


def test_job_times_come_from_the_old_consolidation_state():
    raw = json.dumps({"consolidation": {"last_light_run": "L", "last_deep_run": "D"}})
    with patch("aug.utils.state.read_data_file", return_value=raw):
        s = load_state()
    assert s.jobs == {"dream_light": "L", "dream_deep": "D"}


def test_job_times_of_their_own_win_over_the_old_state():
    raw = json.dumps({"jobs": {"dream_light": "new"}, "consolidation": {"last_light_run": "L"}})
    with patch("aug.utils.state.read_data_file", return_value=raw):
        s = load_state()
    assert s.jobs == {"dream_light": "new"}
