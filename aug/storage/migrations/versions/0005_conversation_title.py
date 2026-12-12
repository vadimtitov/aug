"""Conversation titles: ``conversations.title``.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-12

Adds the nullable ``title`` column to ``conversations`` (only where missing): a
conversation's name on its platform, e.g. a Telegram forum topic's. No data import;
titles fill in as topics are created, renamed or written in. ``downgrade()``
(development only) drops the column.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | Sequence[str] | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("conversations")}
    if "title" not in columns:
        op.add_column("conversations", sa.Column("title", sa.Text(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("conversations") as batch:
        batch.drop_column("title")
