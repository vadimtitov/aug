"""Pending context: ``pending_context``.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-16

Creates ``pending_context`` and its ``context_id`` index (each only where missing):
context queued for a session, shown at the start of its next turn. No data import.
``downgrade()`` (development only) drops the table.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | Sequence[str] | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEX = "pending_context_context_id_idx"


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    if "pending_context" not in inspector.get_table_names():
        op.create_table(
            "pending_context",
            sa.Column(
                "id",
                sa.BigInteger().with_variant(sa.Integer(), "sqlite"),
                autoincrement=True,
                nullable=False,
            ),
            sa.Column("context_id", sa.Text(), nullable=False),
            sa.Column("author", sa.Text(), nullable=False),
            sa.Column("text", sa.Text(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("dropped", sa.Integer(), server_default=sa.text("0"), nullable=False),
            sa.PrimaryKeyConstraint("id", name="pending_context_pkey"),
        )
        present: set[str] = set()
    else:
        present = {index["name"] for index in inspector.get_indexes("pending_context")}
    if _INDEX not in present:
        op.create_index(_INDEX, "pending_context", ["context_id"])


def downgrade() -> None:
    op.drop_table("pending_context")
