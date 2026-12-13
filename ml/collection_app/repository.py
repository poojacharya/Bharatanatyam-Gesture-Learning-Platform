"""SQLite persistence for the local Navarasa collection application."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Iterator


DATABASE_NAME = "collection.sqlite3"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connection(database_path: Path) -> Iterator[sqlite3.Connection]:
    connection = sqlite3.connect(str(database_path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_workspace(workspace_path: Path, name: str) -> dict[str, str]:
    workspace_path = Path(workspace_path).resolve()
    workspace_path.mkdir(parents=True, exist_ok=True)
    (workspace_path / "originals").mkdir(exist_ok=True)
    (workspace_path / "exports").mkdir(exist_ok=True)
    database_path = workspace_path / DATABASE_NAME

    with _connection(database_path) as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS workspace_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS samples (
                sample_id TEXT PRIMARY KEY,
                sha256 TEXT UNIQUE,
                source_file TEXT UNIQUE,
                file_extension TEXT,
                image_format TEXT,
                width INTEGER,
                height INTEGER,
                performer_id TEXT,
                performer_id_verified INTEGER NOT NULL DEFAULT 0,
                performer_id_source TEXT NOT NULL DEFAULT 'unknown',
                session_id TEXT,
                clip_id TEXT,
                source_group_id TEXT,
                capture_date TEXT,
                camera_conditions TEXT,
                media_type TEXT NOT NULL DEFAULT 'image',
                frame_number INTEGER,
                timestamp_ms INTEGER,
                face_visibility_status TEXT NOT NULL DEFAULT 'not_assessed',
                feature_extraction_status TEXT NOT NULL DEFAULT 'not_run',
                duplicate_group_id TEXT,
                excluded INTEGER NOT NULL DEFAULT 0,
                exclusion_reason TEXT,
                source_note TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                withdrawn_at TEXT
            );

            CREATE TABLE IF NOT EXISTS consent_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sample_id TEXT NOT NULL REFERENCES samples(sample_id),
                consent_status TEXT NOT NULL,
                consent_record_ref TEXT,
                recorded_by TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS annotations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sample_id TEXT NOT NULL REFERENCES samples(sample_id),
                annotator_id TEXT NOT NULL,
                rasa_label TEXT,
                annotation_status TEXT NOT NULL,
                expert_review_status TEXT NOT NULL,
                ambiguous INTEGER NOT NULL DEFAULT 0,
                notes TEXT NOT NULL DEFAULT '',
                rubric_version TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_samples_performer
                ON samples(performer_id);
            CREATE INDEX IF NOT EXISTS idx_samples_session
                ON samples(session_id);
            CREATE INDEX IF NOT EXISTS idx_annotations_sample
                ON annotations(sample_id, id);
            CREATE INDEX IF NOT EXISTS idx_consent_sample
                ON consent_records(sample_id, id);
            """
        )
        connection.executemany(
            "INSERT OR IGNORE INTO workspace_meta(key, value) VALUES (?, ?)",
            (
                ("workspace_id", workspace_path.name),
                ("name", name.strip()),
                ("created_at", _now()),
                ("schema_version", "1"),
            ),
        )

    return get_workspace(workspace_path)


def get_workspace(workspace_path: Path) -> dict[str, str]:
    workspace_path = Path(workspace_path).resolve()
    database_path = workspace_path / DATABASE_NAME
    if not database_path.is_file():
        raise FileNotFoundError(f"Workspace database not found: {database_path}")
    with _connection(database_path) as connection:
        rows = connection.execute(
            "SELECT key, value FROM workspace_meta"
        ).fetchall()
    metadata = {row["key"]: row["value"] for row in rows}
    if not metadata.get("name"):
        raise ValueError(f"Workspace metadata is incomplete: {workspace_path}")
    metadata["path"] = str(workspace_path)
    return metadata


def list_workspaces(workspace_root: Path) -> list[dict[str, str]]:
    workspace_root = Path(workspace_root).resolve()
    if not workspace_root.exists():
        return []
    workspaces = []
    for candidate in sorted(workspace_root.iterdir()):
        if candidate.is_dir() and (candidate / DATABASE_NAME).is_file():
            workspaces.append(get_workspace(candidate))
    return workspaces


def add_sample(database_path: Path, sample: dict[str, Any], consent: dict[str, str]) -> None:
    with _connection(database_path) as connection:
        connection.execute(
            """
            INSERT INTO samples(
                sample_id, sha256, source_file, file_extension, image_format,
                width, height, performer_id, performer_id_verified,
                performer_id_source, session_id, clip_id, source_group_id,
                capture_date, camera_conditions, media_type, frame_number,
                timestamp_ms, source_note, created_at
            ) VALUES (
                :sample_id, :sha256, :source_file, :file_extension, :image_format,
                :width, :height, :performer_id, :performer_id_verified,
                :performer_id_source, :session_id, :clip_id, :source_group_id,
                :capture_date, :camera_conditions, :media_type, :frame_number,
                :timestamp_ms, :source_note, :created_at
            )
            """,
            sample,
        )
        connection.execute(
            """
            INSERT INTO consent_records(
                sample_id, consent_status, consent_record_ref,
                recorded_by, recorded_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                sample["sample_id"],
                consent["consent_status"],
                consent.get("consent_record_ref") or None,
                consent["recorded_by"],
                _now(),
            ),
        )


def find_sample_by_hash(database_path: Path, sha256: str) -> dict[str, Any] | None:
    with _connection(database_path) as connection:
        row = connection.execute(
            "SELECT sample_id, source_file FROM samples WHERE sha256 = ?",
            (sha256,),
        ).fetchone()
    return dict(row) if row else None


def list_samples(database_path: Path, include_withdrawn: bool = True) -> list[dict[str, Any]]:
    query = """
        SELECT
            s.*,
            c.consent_status,
            c.consent_record_ref,
            c.recorded_by AS consent_recorded_by,
            a.annotator_id,
            a.rasa_label,
            a.annotation_status,
            a.expert_review_status,
            a.ambiguous,
            a.notes AS annotation_notes,
            a.rubric_version,
            a.recorded_at AS annotation_recorded_at
        FROM samples AS s
        LEFT JOIN consent_records AS c
            ON c.id = (
                SELECT MAX(c2.id) FROM consent_records AS c2
                WHERE c2.sample_id = s.sample_id
            )
        LEFT JOIN annotations AS a
            ON a.id = (
                SELECT MAX(a2.id) FROM annotations AS a2
                WHERE a2.sample_id = s.sample_id
            )
    """
    if not include_withdrawn:
        query += " WHERE s.withdrawn_at IS NULL"
    query += " ORDER BY s.created_at DESC, s.sample_id"

    with _connection(database_path) as connection:
        rows = connection.execute(query).fetchall()
    samples = []
    for row in rows:
        item = dict(row)
        item.setdefault("rasa_label", None)
        item.setdefault("annotator_id", None)
        item.setdefault("annotation_status", None)
        item.setdefault("expert_review_status", None)
        item.setdefault("ambiguous", 0)
        item.setdefault("annotation_notes", "")
        item.setdefault("rubric_version", "draft-0.1")
        samples.append(item)
    return samples


def record_annotation(
    database_path: Path,
    sample_id: str,
    annotation: dict[str, Any],
) -> None:
    with _connection(database_path) as connection:
        sample = connection.execute(
            "SELECT withdrawn_at FROM samples WHERE sample_id = ?",
            (sample_id,),
        ).fetchone()
        if sample is None:
            raise KeyError(f"Unknown sample ID: {sample_id}")
        if sample["withdrawn_at"] is not None:
            raise ValueError("A withdrawn sample cannot be annotated.")
        connection.execute(
            """
            INSERT INTO annotations(
                sample_id, annotator_id, rasa_label, annotation_status,
                expert_review_status, ambiguous, notes, rubric_version, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sample_id,
                annotation["annotator_id"],
                annotation.get("rasa_label") or None,
                annotation["annotation_status"],
                annotation["expert_review_status"],
                int(annotation["ambiguous"]),
                annotation.get("notes", ""),
                annotation["rubric_version"],
                _now(),
            ),
        )


def record_consent(
    database_path: Path,
    sample_id: str,
    consent_status: str,
    consent_record_ref: str | None,
    recorded_by: str,
) -> None:
    with _connection(database_path) as connection:
        sample = connection.execute(
            "SELECT withdrawn_at FROM samples WHERE sample_id = ?",
            (sample_id,),
        ).fetchone()
        if sample is None:
            raise KeyError(f"Unknown sample ID: {sample_id}")
        if sample["withdrawn_at"] is not None:
            raise ValueError("Consent cannot be changed for a withdrawn sample.")
        connection.execute(
            """
            INSERT INTO consent_records(
                sample_id, consent_status, consent_record_ref,
                recorded_by, recorded_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                sample_id,
                consent_status,
                consent_record_ref or None,
                recorded_by,
                _now(),
            ),
        )


def set_excluded(
    database_path: Path,
    sample_id: str,
    excluded: bool,
    reason: str = "",
) -> None:
    with _connection(database_path) as connection:
        cursor = connection.execute(
            """
            UPDATE samples
            SET excluded = ?, exclusion_reason = ?
            WHERE sample_id = ? AND withdrawn_at IS NULL
            """,
            (int(excluded), reason.strip() if excluded else None, sample_id),
        )
        if cursor.rowcount != 1:
            raise KeyError(f"Unknown or withdrawn sample ID: {sample_id}")


def mark_withdrawn(database_path: Path, sample_id: str) -> None:
    """Keep only a random sample-ID tombstone and withdrawal status."""
    now = _now()
    with _connection(database_path) as connection:
        sample = connection.execute(
            "SELECT withdrawn_at FROM samples WHERE sample_id = ?",
            (sample_id,),
        ).fetchone()
        if sample is None:
            raise KeyError(f"Unknown sample ID: {sample_id}")
        if sample["withdrawn_at"] is not None:
            raise ValueError("This sample is already withdrawn.")
        connection.execute("DELETE FROM annotations WHERE sample_id = ?", (sample_id,))
        connection.execute(
            "DELETE FROM consent_records WHERE sample_id = ?", (sample_id,)
        )
        connection.execute(
            """
            UPDATE samples SET
                sha256 = NULL, source_file = NULL, file_extension = NULL,
                image_format = NULL, width = NULL, height = NULL,
                performer_id = NULL, performer_id_verified = 0,
                performer_id_source = 'unknown', session_id = NULL, clip_id = NULL,
                source_group_id = NULL, capture_date = NULL,
                camera_conditions = NULL, media_type = 'image', frame_number = NULL,
                timestamp_ms = NULL, face_visibility_status = 'not_assessed',
                feature_extraction_status = 'not_run', duplicate_group_id = NULL,
                excluded = 1, exclusion_reason = 'Withdrawn', source_note = '',
                withdrawn_at = ?
            WHERE sample_id = ?
            """,
            (now, sample_id),
        )
        connection.execute(
            """
            INSERT INTO consent_records(
                sample_id, consent_status, consent_record_ref,
                recorded_by, recorded_at
            ) VALUES (?, 'withdrawn', NULL, 'withdrawal', ?)
            """,
            (sample_id, now),
        )
