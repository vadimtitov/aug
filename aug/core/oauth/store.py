"""Encrypted token persistence.

Tokens live in the database rather than in hushed because refresh must be
transactional: providers that rotate the refresh token invalidate the old one, so
a lost update permanently disconnects the account.

This module is the encryption half: ``aug.storage.oauth`` stores and returns the
ciphertext; ``load_token`` / ``save_token`` here decrypt and encrypt it. The rest of
the OAuth storage (start tokens, states, connections) is used from
``aug.storage.oauth`` directly.
"""

import base64
import logging
import os
from dataclasses import dataclass
from datetime import datetime

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from aug.storage import oauth
from aug.utils.oauth import TokenResponse

logger = logging.getLogger(__name__)

_NONCE_BYTES = 12


def encrypt(plaintext: str, provider: str, account: str) -> bytes:
    """AES-256-GCM encrypt, bound to (provider, account) as additional data.

    The AAD binding means a row copied over another row fails to decrypt rather
    than silently authenticating as the wrong account.
    """
    nonce = os.urandom(_NONCE_BYTES)
    ciphertext = AESGCM(_key()).encrypt(nonce, plaintext.encode(), _aad(provider, account))
    return nonce + ciphertext


def decrypt(blob: bytes, provider: str, account: str) -> str:
    """Reverse of ``encrypt``.  Raises ``InvalidTag`` if the AAD does not match."""
    nonce, ciphertext = blob[:_NONCE_BYTES], blob[_NONCE_BYTES:]
    return AESGCM(_key()).decrypt(nonce, ciphertext, _aad(provider, account)).decode()


class TokenUnreadable(Exception):
    """A stored token cannot be decrypted — almost always a changed encryption key."""


@dataclass(frozen=True)
class StoredToken:
    """A decrypted token row.  Never logged, never returned to the agent."""

    provider: str
    account: str
    access_token: str
    refresh_token: str | None
    token_type: str
    expires_at: datetime | None
    needs_reauth: bool
    last_error: str | None


async def load_token(provider: str, account: str) -> StoredToken | None:
    """Read and decrypt a stored token, or None if the account is not connected."""
    row = await oauth.load_token(provider, account)
    if row is None:
        return None
    try:
        return _decrypt_row(row, provider, account)
    except InvalidTag as exc:
        raise TokenUnreadable(
            f"{provider}/{account} cannot be decrypted — OAUTH_ENCRYPTION_KEY has "
            f"changed since it was stored. Reconnect the provider."
        ) from exc


async def save_token(provider: str, account: str, token: TokenResponse) -> None:
    """Persist a freshly issued or refreshed token, encrypted."""
    await oauth.save_token(
        provider,
        account,
        access_token_enc=encrypt(token.access_token, provider, account),
        refresh_token_enc=(
            encrypt(token.refresh_token, provider, account) if token.refresh_token else None
        ),
        token_type=token.token_type,
        scopes=token.scope,
        expires_at=token.expires_at,
    )


def _decrypt_row(row: oauth.EncryptedToken, provider: str, account: str) -> StoredToken:
    return StoredToken(
        provider=provider,
        account=account,
        access_token=decrypt(row.access_token_enc, provider, account),
        refresh_token=(
            decrypt(row.refresh_token_enc, provider, account) if row.refresh_token_enc else None
        ),
        token_type=row.token_type,
        expires_at=row.expires_at,
        needs_reauth=row.needs_reauth,
        last_error=row.last_error,
    )


def _key() -> bytes:
    """Decode OAUTH_ENCRYPTION_KEY, failing loudly if it is missing or malformed."""
    raw = os.environ.get("OAUTH_ENCRYPTION_KEY", "")
    if not raw:
        raise RuntimeError("OAUTH_ENCRYPTION_KEY is not set — OAuth tokens cannot be stored")
    key = base64.b64decode(raw)
    if len(key) != 32:
        raise RuntimeError(f"OAUTH_ENCRYPTION_KEY must decode to 32 bytes, got {len(key)}")
    return key


def _aad(provider: str, account: str) -> bytes:
    return f"{provider}|{account}".encode()
