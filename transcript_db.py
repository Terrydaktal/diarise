"""SQLite storage for diarise transcripts and transcription jobs.

The database is the durable output of database-mode transcription.  Segment
text is stored in the same normalized tables used by audioplayer, while the
remaining Whisper metadata is kept as JSON so no useful metadata is lost.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional


SCHEMA_VERSION = 4


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def options_hash(options: Mapping[str, Any]) -> str:
    return hashlib.sha256(_json(options).encode("utf-8")).hexdigest()


def file_signature(path: str) -> tuple[int, int]:
    stat = os.stat(path)
    return int(stat.st_mtime_ns), int(stat.st_size)


def _add_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    if column not in columns:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def ensure_schema(conn: sqlite3.Connection) -> None:
    current_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    had_segments_fts = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'segments_fts'"
    ).fetchone() is not None
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS transcripts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT UNIQUE NOT NULL,
            mtime INTEGER,
            audio_filename TEXT,
            input TEXT,
            anchor_time TEXT,
            anchor_time_src TEXT,
            anchor_time_assumed TEXT,
            anchor_time_uncertain INTEGER DEFAULT 0,
            anchor_time_uncertain_note TEXT,
            anchor_duration_s REAL,
            metadata_json TEXT,
            status TEXT NOT NULL DEFAULT 'complete',
            stage TEXT NOT NULL DEFAULT 'complete',
            source_mtime_ns INTEGER,
            source_size_bytes INTEGER,
            options_hash TEXT,
            error TEXT,
            updated_at TEXT
        );

        CREATE TABLE IF NOT EXISTS segments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transcript_id INTEGER NOT NULL,
            segment_index INTEGER,
            start_time REAL,
            end_time REAL,
            text TEXT,
            FOREIGN KEY(transcript_id) REFERENCES transcripts(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_segments_transcript_id
            ON segments(transcript_id);
        CREATE INDEX IF NOT EXISTS idx_segments_transcript_time
            ON segments(transcript_id, start_time, end_time);

        CREATE TABLE IF NOT EXISTS transcript_jobs (
            input TEXT PRIMARY KEY,
            transcript_id INTEGER,
            source_mtime_ns INTEGER NOT NULL,
            source_size_bytes INTEGER NOT NULL,
            options_hash TEXT NOT NULL,
            status TEXT NOT NULL,
            stage TEXT NOT NULL,
            progress_seconds REAL NOT NULL DEFAULT 0,
            segments_seen INTEGER NOT NULL DEFAULT 0,
            checkpoint_json TEXT,
            error TEXT,
            started_at TEXT,
            updated_at TEXT NOT NULL,
            completed_at TEXT,
            FOREIGN KEY(transcript_id) REFERENCES transcripts(id) ON DELETE SET NULL
        );
        CREATE INDEX IF NOT EXISTS idx_transcript_jobs_status
            ON transcript_jobs(status, updated_at);

        CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts USING fts5(
            text,
            content='segments',
            content_rowid='id',
            tokenize='trigram'
        );
        CREATE TRIGGER IF NOT EXISTS segments_ai AFTER INSERT ON segments BEGIN
            INSERT INTO segments_fts(rowid, text) VALUES (new.id, new.text);
        END;
        CREATE TRIGGER IF NOT EXISTS segments_ad AFTER DELETE ON segments BEGIN
            INSERT INTO segments_fts(segments_fts, rowid, text)
            VALUES ('delete', old.id, old.text);
        END;
        CREATE TRIGGER IF NOT EXISTS segments_au AFTER UPDATE ON segments BEGIN
            INSERT INTO segments_fts(segments_fts, rowid, text)
            VALUES ('delete', old.id, old.text);
            INSERT INTO segments_fts(rowid, text) VALUES (new.id, new.text);
        END;
        """
    )

    # These ALTERs make the writer safe to use with the existing audioplayer
    # database, which predates job/checkpoint columns.
    for table, column, definition in (
        ("transcripts", "audio_filename", "TEXT"),
        ("transcripts", "input", "TEXT"),
        ("transcripts", "anchor_time", "TEXT"),
        ("transcripts", "anchor_time_src", "TEXT"),
        ("transcripts", "anchor_time_assumed", "TEXT"),
        ("transcripts", "anchor_time_uncertain", "INTEGER DEFAULT 0"),
        ("transcripts", "anchor_time_uncertain_note", "TEXT"),
        ("transcripts", "anchor_duration_s", "REAL"),
        ("transcripts", "metadata_json", "TEXT"),
        ("transcripts", "status", "TEXT NOT NULL DEFAULT 'complete'"),
        ("transcripts", "stage", "TEXT NOT NULL DEFAULT 'complete'"),
        ("transcripts", "source_mtime_ns", "INTEGER"),
        ("transcripts", "source_size_bytes", "INTEGER"),
        ("transcripts", "options_hash", "TEXT"),
        ("transcripts", "error", "TEXT"),
        ("transcripts", "updated_at", "TEXT"),
        ("segments", "segment_index", "INTEGER"),
    ):
        _add_column(conn, table, column, definition)

    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_segments_transcript_index "
        "ON segments(transcript_id, segment_index)"
    )

    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_transcripts_input "
        "ON transcripts(input) WHERE input IS NOT NULL AND input <> ''"
    )
    if not had_segments_fts or current_version < SCHEMA_VERSION:
        conn.execute("INSERT INTO segments_fts(segments_fts) VALUES ('rebuild')")
    if current_version < SCHEMA_VERSION:
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    conn.commit()


def connect(path: str) -> sqlite3.Connection:
    db_path = Path(path).expanduser()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=60.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 60000")
    # WAL makes a killed transcription recoverable without leaving a partially
    # committed transcript visible to the player. The -wal file is SQLite's
    # journal, not a diarise output/checkpoint sidecar.
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.DatabaseError:
        pass
    ensure_schema(conn)
    return conn


def transcript_filename(audio_path: str, model_name: str) -> str:
    path = Path(audio_path)
    stem = path.stem
    extension = path.suffix.lstrip(".") or "audio"
    model_slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model_name).strip("-") or "model"
    return f"{stem}_{extension}_whisper_{model_slug}.json"


def _available_transcript_filename(
    conn: sqlite3.Connection,
    audio_path: str,
    model_name: str,
) -> str:
    preferred = transcript_filename(audio_path, model_name)
    row = conn.execute(
        "SELECT input FROM transcripts WHERE filename = ? LIMIT 1",
        (preferred,),
    ).fetchone()
    absolute_path = os.path.abspath(audio_path)
    if row is None or row["input"] == absolute_path:
        return preferred

    stem, suffix = os.path.splitext(preferred)
    path_digest = hashlib.sha256(absolute_path.encode("utf-8")).hexdigest()[:10]
    return f"{stem}_{path_digest}{suffix}"


def _job_row(conn: sqlite3.Connection, input_path: str) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM transcript_jobs WHERE input = ?", (os.path.abspath(input_path),)
    ).fetchone()


def begin_job(
    conn: sqlite3.Connection,
    input_path: str,
    *,
    model_name: str,
    options: Mapping[str, Any],
    equivalent_completed_options: Optional[Mapping[str, Any]] = None,
) -> bool:
    """Claim a job, allowing equivalent options only for a completed result."""
    absolute_input = os.path.abspath(input_path)
    mtime_ns, size_bytes = file_signature(absolute_input)
    normalized_options = dict(options)
    normalized_options.setdefault("model", model_name)
    option_digest = options_hash(normalized_options)
    now = _now()

    conn.execute("BEGIN IMMEDIATE")
    try:
        row = _job_row(conn, absolute_input)
        same_source = bool(
            row is not None
            and row["source_mtime_ns"] == mtime_ns
            and row["source_size_bytes"] == size_bytes
        )
        same_job = same_source and row["options_hash"] == option_digest
        if same_source and row["status"] == "complete":
            equivalent_hash = None
            if equivalent_completed_options is not None:
                equivalent = dict(equivalent_completed_options)
                equivalent.setdefault("model", model_name)
                equivalent_hash = options_hash(equivalent)
            if same_job or (equivalent_hash is not None and row["options_hash"] == equivalent_hash):
                conn.commit()
                return False

        resume_stage = row["stage"] if same_job and row["checkpoint_json"] else "preparing"
        resume_progress = row["progress_seconds"] if same_job else 0.0
        resume_segments = row["segments_seen"] if same_job else 0
        resume_state = row["checkpoint_json"] if same_job else None

        conn.execute(
            """
            INSERT INTO transcript_jobs(
                input, source_mtime_ns, source_size_bytes, options_hash,
                status, stage, progress_seconds, segments_seen, checkpoint_json,
                error, started_at, updated_at, completed_at
            ) VALUES (?, ?, ?, ?, 'running', ?, ?, ?, ?, NULL, ?, ?, NULL)
            ON CONFLICT(input) DO UPDATE SET
                source_mtime_ns = excluded.source_mtime_ns,
                source_size_bytes = excluded.source_size_bytes,
                options_hash = excluded.options_hash,
                status = 'running',
                stage = excluded.stage,
                progress_seconds = excluded.progress_seconds,
                segments_seen = excluded.segments_seen,
                checkpoint_json = excluded.checkpoint_json,
                error = NULL,
                started_at = excluded.started_at,
                updated_at = excluded.updated_at,
                completed_at = NULL
            """,
            (
                absolute_input,
                mtime_ns,
                size_bytes,
                option_digest,
                resume_stage,
                resume_progress,
                resume_segments,
                resume_state,
                now,
                now,
            ),
        )
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise


def get_checkpoint(conn: sqlite3.Connection, input_path: str) -> Optional[dict[str, Any]]:
    row = _job_row(conn, input_path)
    if row is None or not row["checkpoint_json"]:
        return None
    try:
        state = json.loads(row["checkpoint_json"])
    except (TypeError, json.JSONDecodeError):
        state = None
    return {
        "stage": row["stage"],
        "progress_seconds": float(row["progress_seconds"] or 0.0),
        "segments_seen": int(row["segments_seen"] or 0),
        "state": state if isinstance(state, dict) else {},
    }


def checkpoint(
    conn: sqlite3.Connection,
    input_path: str,
    *,
    stage: str,
    progress_seconds: float = 0.0,
    segments_seen: int = 0,
    state: Optional[Mapping[str, Any]] = None,
) -> None:
    conn.execute(
        """
        UPDATE transcript_jobs
        SET stage = ?, progress_seconds = ?, segments_seen = ?,
            checkpoint_json = COALESCE(?, checkpoint_json), updated_at = ?, error = NULL
        WHERE input = ?
        """,
        (
            stage,
            max(0.0, float(progress_seconds)),
            max(0, int(segments_seen)),
            _json(dict(state)) if state is not None else None,
            _now(),
            os.path.abspath(input_path),
        ),
    )
    conn.commit()


def fail_job(conn: sqlite3.Connection, input_path: str, error: str) -> None:
    conn.execute(
        """
        UPDATE transcript_jobs
        SET status = 'failed', error = ?, updated_at = ?
        WHERE input = ?
        """,
        (error[-4000:], _now(), os.path.abspath(input_path)),
    )
    conn.commit()


def store_transcript(
    conn: sqlite3.Connection,
    payload: Mapping[str, Any],
    *,
    source_path: str,
    options: Mapping[str, Any],
) -> str:
    """Atomically replace one transcript and its segments, then complete its job."""
    absolute_source = os.path.abspath(source_path)
    mtime_ns, size_bytes = file_signature(absolute_source)
    model_name = str(payload.get("model") or "model")
    metadata = {key: value for key, value in payload.items() if key != "segments"}
    segments = payload.get("segments")
    if not isinstance(segments, list):
        raise ValueError("transcription payload has no segment list")
    now = _now()

    conn.execute("BEGIN IMMEDIATE")
    try:
        existing = conn.execute(
            "SELECT id, filename FROM transcripts WHERE input = ? LIMIT 1",
            (absolute_source,),
        ).fetchone()
        filename = (
            str(existing["filename"])
            if existing is not None
            else _available_transcript_filename(conn, absolute_source, model_name)
        )
        if existing is None:
            conn.execute(
                """
                INSERT INTO transcripts(
                    filename, mtime, audio_filename, input, anchor_time,
                    anchor_time_src, anchor_time_assumed, anchor_time_uncertain,
                    anchor_time_uncertain_note, anchor_duration_s, metadata_json,
                    status, stage, source_mtime_ns, source_size_bytes,
                    options_hash, error, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running', 'committing', ?, ?, ?, NULL, ?)
                """,
                (
                    filename,
                    mtime_ns // 1_000_000_000,
                    os.path.basename(absolute_source),
                    absolute_source,
                    payload.get("anchor_time"),
                    payload.get("anchor_time_src"),
                    payload.get("anchor_time_assumed"),
                    int(bool(payload.get("anchor_time_uncertain", False))),
                    payload.get("anchor_time_uncertain_note"),
                    payload.get("anchor_duration_s"),
                    _json(metadata),
                    mtime_ns,
                    size_bytes,
                    options_hash(options),
                    now,
                ),
            )
            transcript_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
        else:
            transcript_id = int(existing["id"])
            conn.execute(
                """
                UPDATE transcripts SET
                    filename = ?, mtime = ?, audio_filename = ?, input = ?,
                    anchor_time = ?, anchor_time_src = ?, anchor_time_assumed = ?,
                    anchor_time_uncertain = ?, anchor_time_uncertain_note = ?,
                    anchor_duration_s = ?, metadata_json = ?, status = 'running',
                    stage = 'committing', source_mtime_ns = ?, source_size_bytes = ?,
                    options_hash = ?, error = NULL, updated_at = ?
                WHERE id = ?
                """,
                (
                    filename,
                    mtime_ns // 1_000_000_000,
                    os.path.basename(absolute_source),
                    absolute_source,
                    payload.get("anchor_time"),
                    payload.get("anchor_time_src"),
                    payload.get("anchor_time_assumed"),
                    int(bool(payload.get("anchor_time_uncertain", False))),
                    payload.get("anchor_time_uncertain_note"),
                    payload.get("anchor_duration_s"),
                    _json(metadata),
                    mtime_ns,
                    size_bytes,
                    options_hash(options),
                    now,
                    transcript_id,
                ),
            )

        conn.execute("DELETE FROM segments WHERE transcript_id = ?", (transcript_id,))
        conn.executemany(
            "INSERT INTO segments(transcript_id, segment_index, start_time, end_time, text) VALUES (?, ?, ?, ?, ?)",
            (
                (
                    transcript_id,
                    index,
                    float(segment.get("start", 0.0)),
                    float(segment.get("end", 0.0)),
                    str(segment.get("text", "")),
                )
                for index, segment in enumerate(segments)
                if isinstance(segment, Mapping)
            ),
        )
        conn.execute(
            "UPDATE transcripts SET status = 'complete', stage = 'complete', error = NULL, updated_at = ? WHERE id = ?",
            (now, transcript_id),
        )
        conn.execute(
            """
            UPDATE transcript_jobs
            SET transcript_id = ?, status = 'complete', stage = 'complete',
                progress_seconds = ?, segments_seen = ?, checkpoint_json = NULL,
                error = NULL, updated_at = ?, completed_at = ?
            WHERE input = ?
            """,
            (
                transcript_id,
                float(payload.get("duration") or payload.get("anchor_duration_s") or 0.0),
                len(segments),
                now,
                now,
                absolute_source,
            ),
        )
        conn.commit()
        return filename
    except Exception:
        conn.rollback()
        raise


def close(conn: sqlite3.Connection) -> None:
    conn.close()
