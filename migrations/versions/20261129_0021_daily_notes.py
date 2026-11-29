"""Persist private daily notes and scoped learning evidence."""

import sqlalchemy as sa
from alembic import op

revision = "20261129_0021"
down_revision = "20261117_0020"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "notes_study_days",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.String(128), nullable=False),
        sa.Column("curriculum_key", sa.String(), nullable=False),
        sa.Column("unit_id", sa.String(), nullable=False),
        sa.Column("study_date", sa.Date(), nullable=False),
        sa.Column("lesson", sa.JSON(), nullable=False),
    )
    op.create_table(
        "notes_study_events",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.String(128), nullable=False),
        sa.Column("curriculum_key", sa.String(), nullable=False),
        sa.Column("unit_id", sa.String(), nullable=False),
        sa.Column("skill_id", sa.String(), nullable=False),
        sa.Column("study_date", sa.Date(), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("item_id", sa.String(64), nullable=False),
        sa.Column("correct", sa.Boolean()),
        sa.Column("assisted", sa.Boolean(), nullable=False),
        sa.Column("seconds", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_notes_study_scope", "notes_study_events", ["user_id", "curriculum_key", "unit_id", "study_date"])
    op.create_index("ix_notes_study_activity", "notes_study_events", ["user_id", "study_date"])


def downgrade():
    op.drop_table("notes_study_events")
    op.drop_table("notes_study_days")
