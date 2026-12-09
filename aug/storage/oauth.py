"""OAuth: start-link tokens, authorizations in flight, and granted tokens.

Tokens are stored and returned as ciphertext; encrypting and decrypting them is
``aug/core/oauth/store.py``'s job. Start tokens and states live ten minutes and are
single-use: claiming one deletes it in the same statement that reads it.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.ext.asyncio import AsyncSession

from aug.storage import schema
from aug.storage.database import get_database
from aug.storage.timestamps import now, utc_or_none

# How long a start link, or an authorization in flight, stays claimable.
_CLAIMABLE_FOR = timedelta(minutes=10)


@dataclass(frozen=True)
class ClaimedStartToken:
    """What a start link was minted for."""

    provider: str
    account: str


@dataclass(frozen=True)
class ClaimedState:
    """An authorization the callback completes: who it is for and its PKCE verifier."""

    provider: str
    account: str
    code_verifier: str
    redirect_uri: str
    issuer: str | None


@dataclass(frozen=True)
class Connection:
    """A connected (provider, account) and whether it needs re-authorization."""

    provider: str
    account: str
    needs_reauth: bool


@dataclass(frozen=True)
class EncryptedToken:
    """A stored token, its secrets still encrypted."""

    provider: str
    account: str
    access_token_enc: bytes
    refresh_token_enc: bytes | None
    token_type: str
    scopes: str
    expires_at: datetime | None
    needs_reauth: bool
    last_error: str | None


async def create_start_token(token: str, provider: str, account: str) -> None:
    """Record a start-link token, claimable once within ten minutes."""
    async with get_database().session() as session, session.begin():
        session.add(
            schema.OAuthStartToken(
                token=token,
                provider=provider,
                account=account,
                expires_at=await now(session) + _CLAIMABLE_FOR,
            )
        )


async def claim_start_token(token: str) -> ClaimedStartToken | None:
    """Consume a start-link token, or ``None`` if there is no live one."""
    table = schema.OAuthStartToken
    async with get_database().session() as session, session.begin():
        statement = (
            sa.delete(table)
            .where(table.token == token, table.expires_at > await now(session))
            .returning(table.provider, table.account)
        )
        row = await _claim(session, statement)
    return ClaimedStartToken(provider=row.provider, account=row.account) if row else None


async def create_state(
    state: str,
    provider: str,
    account: str,
    code_verifier: str,
    redirect_uri: str,
    issuer: str | None,
) -> None:
    """Record a pending authorization, claimable once by the callback within ten minutes."""
    async with get_database().session() as session, session.begin():
        session.add(
            schema.OAuthState(
                state=state,
                provider=provider,
                account=account,
                code_verifier=code_verifier,
                redirect_uri=redirect_uri,
                issuer=issuer,
                expires_at=await now(session) + _CLAIMABLE_FOR,
            )
        )


async def claim_state(state: str) -> ClaimedState | None:
    """Consume a pending authorization, or ``None`` if there is no live one.

    One ``DELETE … RETURNING`` makes it single-use and race-free: two concurrent
    callbacks with the same state cannot both get the row.
    """
    table = schema.OAuthState
    async with get_database().session() as session, session.begin():
        statement = (
            sa.delete(table)
            .where(table.state == state, table.expires_at > await now(session))
            .returning(
                table.provider, table.account, table.code_verifier, table.redirect_uri, table.issuer
            )
        )
        row = await _claim(session, statement)
    if row is None:
        return None
    return ClaimedState(
        provider=row.provider,
        account=row.account,
        code_verifier=row.code_verifier,
        redirect_uri=row.redirect_uri,
        issuer=row.issuer,
    )


async def load_token(provider: str, account: str) -> EncryptedToken | None:
    """The stored token of (provider, account), or ``None`` if it is not connected."""
    async with get_database().session() as session:
        row = await session.get(schema.OAuthToken, (provider, account))
        if row is None:
            return None
        return EncryptedToken(
            provider=row.provider,
            account=row.account,
            access_token_enc=row.access_token_enc,
            refresh_token_enc=row.refresh_token_enc,
            token_type=row.token_type,
            scopes=row.scopes,
            expires_at=utc_or_none(row.expires_at),
            needs_reauth=row.needs_reauth,
            last_error=row.last_error,
        )


async def save_token(
    provider: str,
    account: str,
    *,
    access_token_enc: bytes,
    refresh_token_enc: bytes | None,
    token_type: str,
    scopes: str,
    expires_at: datetime | None,
) -> None:
    """Insert or replace the token of (provider, account), healthy again.

    A ``None`` refresh token keeps the stored one: a provider that does not rotate
    omits it from a refresh.
    """
    table = schema.OAuthToken
    database = get_database()
    insert = _insert_for(database.engine.dialect.name)
    async with database.session() as session, session.begin():
        stamp = await now(session)
        statement = insert(table).values(
            provider=provider,
            account=account,
            access_token_enc=access_token_enc,
            refresh_token_enc=refresh_token_enc,
            token_type=token_type,
            scopes=scopes,
            expires_at=utc_or_none(expires_at),
            needs_reauth=False,
            last_error=None,
            updated_at=stamp,
        )
        excluded = statement.excluded
        statement = statement.on_conflict_do_update(
            index_elements=[table.provider, table.account],
            set_={
                "access_token_enc": excluded.access_token_enc,
                "refresh_token_enc": sa.func.coalesce(
                    excluded.refresh_token_enc, table.refresh_token_enc
                ),
                "token_type": excluded.token_type,
                "scopes": excluded.scopes,
                "expires_at": excluded.expires_at,
                "needs_reauth": False,
                "last_error": None,
                "updated_at": stamp,
            },
        )
        await session.execute(statement)


async def delete_token(provider: str, account: str) -> None:
    """Forget the token of (provider, account), if there is one."""
    table = schema.OAuthToken
    async with get_database().session() as session, session.begin():
        await session.execute(
            sa.delete(table).where(table.provider == provider, table.account == account)
        )


async def mark_needs_reauth(provider: str, account: str, error: str) -> None:
    """Flag the token of (provider, account) as dead, keeping the row and the error."""
    table = schema.OAuthToken
    async with get_database().session() as session, session.begin():
        statement = (
            sa.update(table)
            .where(table.provider == provider, table.account == account)
            .values(needs_reauth=True, last_error=error, updated_at=await now(session))
        )
        await session.execute(statement, execution_options={"synchronize_session": False})


async def count_connections(provider: str) -> int:
    """How many accounts are connected for ``provider``."""
    table = schema.OAuthToken
    async with get_database().session() as session:
        count = await session.scalar(
            sa.select(sa.func.count()).select_from(table).where(table.provider == provider)
        )
        return count or 0


async def list_connections() -> list[Connection]:
    """Every connected (provider, account), with its health, by provider then account."""
    table = schema.OAuthToken
    statement = sa.select(table.provider, table.account, table.needs_reauth).order_by(
        table.provider, table.account
    )
    async with get_database().session() as session:
        rows = await session.execute(statement)
        return [
            Connection(provider=row.provider, account=row.account, needs_reauth=row.needs_reauth)
            for row in rows
        ]


async def _claim(session: AsyncSession, statement: sa.Delete) -> sa.Row | None:
    """Run a claiming ``DELETE … RETURNING``: the row it deleted, if any."""
    result = await session.execute(statement, execution_options={"synchronize_session": False})
    return result.first()


def _insert_for(dialect: str):
    """The dialect's INSERT, which has ``on_conflict_do_update``."""
    if dialect == "postgresql":
        return postgresql.insert
    if dialect == "sqlite":
        return sqlite.insert
    raise RuntimeError(f"No upsert for database dialect {dialect!r}")
