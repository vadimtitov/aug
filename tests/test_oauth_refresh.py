"""Tests for aug/core/oauth/refresh.py — on-demand token refresh.

Runs on a real (SQLite) database. This is the part of the design that forced
tokens into the database rather than
hushed: rotating providers invalidate the old refresh token, so a lost update or
a double refresh disconnects the account permanently.

Behaviors under test:
  - concurrent callers for one account trigger exactly one token exchange
  - a rotated refresh token is what the next refresh uses
  - invalid_grant → account flagged for re-auth, row kept, no exception escapes
  - a reuse race is retried once rather than killing the account
"""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from aug.core.oauth.providers import ProviderConfig
from aug.core.oauth.refresh import TokenRefresher
from aug.core.oauth.store import decrypt, encrypt
from aug.storage import Database, oauth

_SPOTIFY = ProviderConfig(
    authorize_url="https://accounts.spotify.com/authorize",
    token_url="https://accounts.spotify.com/api/token",
    api_base="https://api.spotify.com",
    scopes=["user-read-private"],
)


async def _stored_token(expires_in_seconds: int = 5) -> None:
    """The spotify/primary row, close enough to expiry to need a refresh."""
    await oauth.save_token(
        "spotify",
        "primary",
        access_token_enc=encrypt("at-old", "spotify", "primary"),
        refresh_token_enc=encrypt("rt-old", "spotify", "primary"),
        token_type="Bearer",
        scopes="",
        expires_at=datetime.now(UTC) + timedelta(seconds=expires_in_seconds),
    )


async def _row() -> oauth.EncryptedToken:
    row = await oauth.load_token("spotify", "primary")
    assert row is not None
    return row


def _make_state(handler):
    return SimpleNamespace(
        oauth_providers={"spotify": _SPOTIFY},
        oauth_transport=httpx.MockTransport(handler),
    )


@pytest.fixture(autouse=True)
def _client_credentials(monkeypatch):
    monkeypatch.setenv("SPOTIFY_CLIENT_ID", "cid")
    monkeypatch.setenv("SPOTIFY_CLIENT_SECRET", "csecret")


async def test_concurrent_callers_refresh_exactly_once(db: Database):
    """Five callers, one exchange. Two would invalidate each other on a rotating provider."""
    calls: list[httpx.Request] = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            200, json={"access_token": "at-new", "refresh_token": "rt-new", "expires_in": 3600}
        )

    await _stored_token()
    refresher = TokenRefresher(_make_state(handler))

    results = await asyncio.gather(*(refresher.valid_token("spotify", "primary") for _ in range(5)))

    assert len(calls) == 1
    assert {token.access_token for token in results} == {"at-new"}
    row = await _row()
    assert decrypt(row.refresh_token_enc, "spotify", "primary") == "rt-new"  # type: ignore[arg-type]
    assert decrypt(row.access_token_enc, "spotify", "primary") == "at-new"
    assert row.expires_at is not None and row.expires_at > datetime.now(UTC) + timedelta(minutes=59)


async def test_rotated_refresh_token_is_used_by_the_next_refresh(db: Database):
    """The rotated token must be persisted, or the account dies at the next renewal."""
    sent: list[str] = []

    def handler(request):
        form = dict(httpx.QueryParams(request.content.decode()))
        sent.append(form["refresh_token"])
        return httpx.Response(
            200,
            json={"access_token": "at", "refresh_token": f"rt-{len(sent)}", "expires_in": 0},
        )

    await _stored_token()
    refresher = TokenRefresher(_make_state(handler))

    await refresher.valid_token("spotify", "primary")
    await refresher.valid_token("spotify", "primary")

    assert sent == ["rt-old", "rt-1"]


async def test_invalid_grant_flags_the_account_and_keeps_the_row(db: Database):
    """A revoked grant is terminal: flag it, keep the row so the failure is explainable."""

    def handler(request):
        return httpx.Response(400, json={"error": "invalid_grant"})

    await _stored_token()
    refresher = TokenRefresher(_make_state(handler))

    token = await refresher.valid_token("spotify", "primary")

    assert token.needs_reauth is True
    assert "invalid_grant" in token.last_error
    row = await _row()  # row retained, not deleted
    assert row.needs_reauth is True
    assert row.last_error == "invalid_grant"
    assert decrypt(row.refresh_token_enc, "spotify", "primary") == "rt-old"  # type: ignore[arg-type]


async def test_refresh_token_reuse_is_retried_once(db: Database):
    """A reuse race is transient — retry rather than declaring the account dead."""
    attempts: list[httpx.Request] = []

    def handler(request):
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(400, json={"error": "refresh_token_reused"})
        return httpx.Response(200, json={"access_token": "at-new", "expires_in": 3600})

    await _stored_token()
    refresher = TokenRefresher(_make_state(handler))

    token = await refresher.valid_token("spotify", "primary")

    assert len(attempts) == 2
    assert token.access_token == "at-new"
    assert token.needs_reauth is False
    row = await _row()
    assert decrypt(row.access_token_enc, "spotify", "primary") == "at-new"
    # No rotation in the response: the stored refresh token is kept.
    assert decrypt(row.refresh_token_enc, "spotify", "primary") == "rt-old"  # type: ignore[arg-type]
    assert row.needs_reauth is False


async def test_a_token_far_from_expiry_is_returned_without_a_refresh(db: Database):
    calls: list[httpx.Request] = []
    await _stored_token(expires_in_seconds=3600)
    refresher = TokenRefresher(_make_state(lambda request: calls.append(request)))

    token = await refresher.valid_token("spotify", "primary")

    assert token is not None and token.access_token == "at-old"
    assert calls == []


async def test_an_account_never_connected_is_none(db: Database):
    refresher = TokenRefresher(_make_state(lambda request: None))

    assert await refresher.valid_token("spotify", "primary") is None
