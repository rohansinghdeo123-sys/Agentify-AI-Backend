"""Regression coverage for additive repairs on long-lived databases."""

from __future__ import annotations

import importlib.util
from datetime import date
import os
from pathlib import Path
import subprocess
import sys

import sqlalchemy as sa
import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory

import models  # noqa: F401 - register the complete legacy schema
from database import Base
from scripts.migrate import _alembic_config


HQ_TABLES = (
    "agent_hq_messages",
    "agent_hq_recommendation_decisions",
    "agent_hq_schedules",
    "agent_hq_runs",
)
NOTES_TABLES = ("notes_study_days", "notes_study_events")
HEAD = ScriptDirectory.from_config(_alembic_config()).get_current_head()


MIGRATION_PATH = (
    Path(__file__).parents[1]
    / "migrations"
    / "versions"
    / "20260826_0014_reconcile_published_source_hash.py"
)


def _migration_module():
    spec = importlib.util.spec_from_file_location("schema_reconciliation_0014", MIGRATION_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _legacy_content_table(connection: sa.Connection) -> None:
    connection.execute(
        sa.text(
            "CREATE TABLE content_chapters ("
            "id INTEGER PRIMARY KEY, source_hash VARCHAR, status VARCHAR)"
        )
    )
    connection.execute(
        sa.text(
            "INSERT INTO content_chapters (id, source_hash, status) VALUES "
            "(1, 'approved-hash', 'approved'), "
            "(2, 'published-hash', 'published'), "
            "(3, 'draft-hash', 'draft')"
        )
    )


def test_reconciliation_adds_and_backfills_missing_column() -> None:
    engine = sa.create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        _legacy_content_table(connection)
        migration = _migration_module()
        migration.op = Operations(MigrationContext.configure(connection))

        migration.upgrade()

        columns = {item["name"] for item in sa.inspect(connection).get_columns("content_chapters")}
        assert "published_source_hash" in columns
        rows = connection.execute(
            sa.text(
                "SELECT id, published_source_hash FROM content_chapters ORDER BY id"
            )
        ).all()
        assert rows == [(1, "approved-hash"), (2, "published-hash"), (3, "")]


def test_reconciliation_is_idempotent() -> None:
    engine = sa.create_engine("sqlite:///:memory:")
    with engine.begin() as connection:
        _legacy_content_table(connection)
        migration = _migration_module()
        migration.op = Operations(MigrationContext.configure(connection))

        migration.upgrade()
        migration.upgrade()

        columns = [item["name"] for item in sa.inspect(connection).get_columns("content_chapters")]
        assert columns.count("published_source_hash") == 1


def test_migration_entrypoint_bootstraps_and_reopens_a_clean_database(tmp_path: Path) -> None:
    root = Path(__file__).parents[1]
    database_path = tmp_path / "clean-agentify.db"
    env = {
        **os.environ,
        "ALLOW_SQLITE_FALLBACK": "true",
        "DATABASE_URL": f"sqlite:///{database_path.as_posix()}",
    }

    for _ in range(2):
        result = subprocess.run(
            [sys.executable, str(root / "scripts" / "migrate.py")],
            cwd=root,
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr

    engine = sa.create_engine(env["DATABASE_URL"])
    with engine.connect() as connection:
        inspector = sa.inspect(connection)
        tables = set(inspector.get_table_names())
        assert {"user_progress", "content_chapters", "planning_learning_events"} <= tables
        assert set(HQ_TABLES) <= tables
        assert set(NOTES_TABLES) <= tables
        columns = {
            item["name"] for item in inspector.get_columns("content_chapters")
        }
        assert "published_source_hash" in columns
        version = connection.execute(sa.text("SELECT version_num FROM alembic_version")).scalar_one()
        assert version == HEAD


def test_deployment_commands_run_schema_entrypoint_before_server() -> None:
    root = Path(__file__).parents[1]
    assert "python scripts/migrate.py && uvicorn" in (root / "Procfile").read_text()
    assert "python scripts/migrate.py && uvicorn" in (root / "Dockerfile").read_text()


def test_migration_entrypoint_accepts_empty_local_database_url(tmp_path: Path) -> None:
    root = Path(__file__).parents[1]
    env = {
        **os.environ,
        "ALLOW_SQLITE_FALLBACK": "true",
        "DATABASE_URL": "",
    }
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "migrate.py")],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    engine = sa.create_engine(f"sqlite:///{(tmp_path / 'ai_educator.db').as_posix()}")
    with engine.connect() as connection:
        version = connection.execute(sa.text("SELECT version_num FROM alembic_version")).scalar_one()
        assert version == HEAD


@pytest.mark.parametrize("existing_notes", [False, True])
def test_migration_entrypoint_upgrades_an_unversioned_legacy_database(tmp_path: Path, existing_notes: bool) -> None:
    root = Path(__file__).parents[1]
    database_path = tmp_path / "legacy-agentify.db"
    database_url = f"sqlite:///{database_path.as_posix()}"
    legacy_engine = sa.create_engine(database_url)
    Base.metadata.create_all(bind=legacy_engine)
    with legacy_engine.begin() as connection:
        for table_name in HQ_TABLES:
            Base.metadata.tables[table_name].drop(connection)
        if existing_notes:
            notes = Base.metadata.tables["notes_study_days"]
            connection.execute(notes.insert().values(
                id="saved-day", user_id="learner", curriculum_key="chemistry", unit_id="matter",
                study_date=date(2026, 11, 29), lesson={"tasks": []},
            ))
            connection.execute(sa.text("DROP INDEX ix_notes_study_scope"))
        else:
            for table_name in NOTES_TABLES:
                Base.metadata.tables[table_name].drop(connection)
        connection.execute(
            sa.text("ALTER TABLE content_chapters DROP COLUMN published_source_hash")
        )

    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "migrate.py")],
        cwd=root,
        env={
            **os.environ,
            "ALLOW_SQLITE_FALLBACK": "true",
            "DATABASE_URL": database_url,
        },
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    with legacy_engine.connect() as connection:
        inspector = sa.inspect(connection)
        assert set(HQ_TABLES + NOTES_TABLES) <= set(inspector.get_table_names())
        assert {index["name"] for index in inspector.get_indexes("notes_study_events")} == {
            "ix_notes_study_scope", "ix_notes_study_activity",
        }
        if existing_notes:
            assert connection.execute(sa.text("SELECT id FROM notes_study_days")).scalar_one() == "saved-day"
        assert any(
            item["name"] == "uq_agent_hq_run_request"
            and item["column_names"] == ["actor_uid", "request_id"]
            for item in inspector.get_unique_constraints("agent_hq_runs")
        )
        columns = {
            item["name"] for item in inspector.get_columns("content_chapters")
        }
        assert "published_source_hash" in columns
        version = connection.execute(sa.text("SELECT version_num FROM alembic_version")).scalar_one()
        assert version == HEAD
