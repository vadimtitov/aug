"""The Claude login AUG's Claude Code agents run on: a one-year ``claude setup-token``
token in hushed, renewed through a short sign-in started from chat.

A setup token never refreshes, so it never dies on a failed refresh, and any number of
Claude processes can share it.  When it was issued is kept in the database
(``service_state`` ``claude_login``) and, for the life of the process, in memory
(``current_login``): it is read once at startup and set by ``LoginAttempt.complete()``,
the only way it changes.  The harness reads the memory on every turn, never the
database, and restarts its processes on a new login.  An expired or revoked login shows
as the ``login`` error, whose message names /claude_login.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import claude_agent_sdk

from aug.storage import service_state
from aug.utils.claude_setup_token import SetupToken
from aug.utils.hushed import write_secret

logger = logging.getLogger(__name__)

LOGIN_LIFETIME = timedelta(days=365)
# The hushed secret holding the Claude login (``claude setup-token``).
TOKEN_SECRET = "CLAUDE_CODE_OAUTH_TOKEN"
# The service_state key recording when that login was issued: {"issued_at": iso}.
LOGIN_STATE_KEY = "claude_login"
BUNDLED_CLI = Path(claude_agent_sdk.__file__).parent / "_bundled" / "claude"


@dataclass(frozen=True)
class LoginStatus:
    """The login made through AUG, if any (a token set by hand has no known date)."""

    issued_at: datetime | None

    @property
    def expires_at(self) -> datetime | None:
        return self.issued_at + LOGIN_LIFETIME if self.issued_at else None


class CurrentLogin:
    """When the login was issued, as this process knows it: read from the database
    once at startup (``load()``), then set by every /claude_login that completes.
    Reading it never waits on the database."""

    def __init__(self) -> None:
        self.issued_at: datetime | None = None

    async def load(self) -> None:
        """Read the login from the database.  A failed read logs a warning and counts
        as no login: the worst case is one restart of each process at its next turn
        after a later /claude_login."""
        try:
            value = await service_state.get(LOGIN_STATE_KEY)
            issued = (value or {}).get("issued_at")
            self.issued_at = datetime.fromisoformat(issued) if issued else None
        except Exception as e:  # never CancelledError: a BaseException
            logger.warning("claude login not read, starting with none: %r", e)
            self.issued_at = None


current_login = CurrentLogin()


def login_status() -> LoginStatus:
    """The login made through AUG; ``issued_at`` None when there is none."""
    return LoginStatus(issued_at=current_login.issued_at)


class LoginAttempt:
    """One sign-in: ``url`` to open, then ``complete(code)`` with the code the sign-in
    page shows.  ``cancel()`` ends it without a login."""

    def __init__(self, setup: SetupToken, url: str) -> None:
        self._setup = setup
        self.url = url

    async def complete(self, code: str) -> LoginStatus:
        """Exchange *code* for a token and make it the login.  The token never leaves
        hushed.  Raises SetupTokenError (code refused) or HushedError (not stored)."""
        try:
            token = await self._setup.finish(code)
        finally:
            await self._setup.close()
        await asyncio.to_thread(write_secret, TOKEN_SECRET, token)
        issued = datetime.now(UTC)
        await service_state.put(LOGIN_STATE_KEY, {"issued_at": issued.isoformat()})
        current_login.issued_at = issued
        logger.info("claude login renewed, expires %s", (issued + LOGIN_LIFETIME).date())
        return LoginStatus(issued_at=issued)

    async def cancel(self) -> None:
        await self._setup.close()


async def start_login() -> LoginAttempt:
    """Start a sign-in.  Raises SetupTokenError when the Claude CLI won't start one."""
    setup = SetupToken(BUNDLED_CLI)
    try:
        url = await setup.start()
    except BaseException:
        await setup.close()
        raise
    return LoginAttempt(setup, url)
