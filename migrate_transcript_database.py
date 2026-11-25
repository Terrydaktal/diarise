#!/usr/bin/env python3
"""Import legacy diarise JSON metadata and repair incomplete SQLite rows."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import transcript_db


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _legacy_options_hash(filename: str, model: Any) -> str:
    return transcript_db.options_hash({
        "legacy_json_import": True,
        "filename": filename,
        "model": model,
    })


def _source_signature(input_path: str) -> tuple[int, int]:
    try:
        stat = os.stat(input_path)
    except OSError:
        return 0, 0
    return int(stat.st_mtime_ns), int(stat.st_size)


def _metadata(data: Mapping[str, Any]) -> str:
    return json.dumps(
        {key: value for key, value in data.items() if key != "segments"},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def migrate(json_dir: Path, database_path: Path) -> tuple[int, int, int]:
    conn = transcript_db.connect(str(database_path))
    imported_metadata = 0
    repaired_segments = 0
    failed = 0
    try:
        conn.execute("BEGIN IMMEDIATE")
        now = _now()
        for json_path in sorted(json_dir.glob("*.json")):
            conn.execute("SAVEPOINT migrate_file")
            repaired_for_file = 0
            try:
                with json_path.open("r", encoding="utf-8") as stream:
                    data = json.load(stream)
                segments = data.get("segments")
                if not isinstance(segments, list):
                    raise ValueError("missing top-level segments list")
                if not all(isinstance(segment, Mapping) for segment in segments):
                    raise ValueError("segments must contain objects only")

                filename = json_path.name
                input_path = str(data.get("input") or "")
                audio_filename = Path(input_path).name if input_path else ""
                mtime_ns, size_bytes = _source_signature(input_path)
                json_stat = json_path.stat()
                legacy_hash = _legacy_options_hash(filename, data.get("model"))

                row = conn.execute(
                    "SELECT id FROM transcripts WHERE filename = ? LIMIT 1", (filename,)
                ).fetchone()
                if row is None:
                    conn.execute(
                        """
                        INSERT INTO transcripts(
                            filename, mtime, audio_filename, input, anchor_time,
                            anchor_time_src, anchor_time_assumed, anchor_time_uncertain,
                            anchor_time_uncertain_note, anchor_duration_s, metadata_json,
                            status, stage, source_mtime_ns, source_size_bytes,
                            options_hash, error, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'complete', 'complete', ?, ?, ?, NULL, ?)
                        """,
                        (
                            filename,
                            int(json_stat.st_mtime),
                            audio_filename,
                            input_path,
                            data.get("anchor_time"),
                            data.get("anchor_time_src"),
                            data.get("anchor_time_assumed"),
                            int(bool(data.get("anchor_time_uncertain", False))),
                            data.get("anchor_time_uncertain_note"),
                            data.get("anchor_duration_s"),
                            _metadata(data),
                            mtime_ns,
                            size_bytes,
                            legacy_hash,
                            now,
                        ),
                    )
                    transcript_id = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
                else:
                    transcript_id = int(row["id"])
                    conn.execute(
                        """
                        UPDATE transcripts SET
                            mtime = ?, audio_filename = ?, input = ?, anchor_time = ?,
                            anchor_time_src = ?, anchor_time_assumed = ?,
                            anchor_time_uncertain = ?, anchor_time_uncertain_note = ?,
                            anchor_duration_s = ?, metadata_json = ?, status = 'complete',
                            stage = 'complete', source_mtime_ns = ?, source_size_bytes = ?,
                            options_hash = ?, error = NULL, updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            int(json_stat.st_mtime),
                            audio_filename,
                            input_path,
                            data.get("anchor_time"),
                            data.get("anchor_time_src"),
                            data.get("anchor_time_assumed"),
                            int(bool(data.get("anchor_time_uncertain", False))),
                            data.get("anchor_time_uncertain_note"),
                            data.get("anchor_duration_s"),
                            _metadata(data),
                            mtime_ns,
                            size_bytes,
                            legacy_hash,
                            now,
                            transcript_id,
                        ),
                    )
                existing_count = conn.execute(
                    "SELECT count(*) FROM segments WHERE transcript_id = ?", (transcript_id,)
                ).fetchone()[0]
                if existing_count != len(segments):
                    conn.execute("DELETE FROM segments WHERE transcript_id = ?", (transcript_id,))
                    conn.executemany(
                        """
                        INSERT INTO segments(
                            transcript_id, segment_index, start_time, end_time, text
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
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
                    repaired_for_file = len(segments)

                if input_path:
                    conn.execute(
                        """
                        INSERT INTO transcript_jobs(
                            input, transcript_id, source_mtime_ns, source_size_bytes,
                            options_hash, status, stage, progress_seconds, segments_seen,
                            checkpoint_json, error, started_at, updated_at, completed_at
                        ) VALUES (?, ?, ?, ?, ?, 'complete', 'complete', ?, ?, NULL, NULL, ?, ?, ?)
                        ON CONFLICT(input) DO UPDATE SET
                            transcript_id = excluded.transcript_id,
                            source_mtime_ns = excluded.source_mtime_ns,
                            source_size_bytes = excluded.source_size_bytes,
                            options_hash = excluded.options_hash,
                            status = 'complete', stage = 'complete',
                            progress_seconds = excluded.progress_seconds,
                            segments_seen = excluded.segments_seen,
                            checkpoint_json = NULL, error = NULL,
                            updated_at = excluded.updated_at,
                            completed_at = excluded.completed_at
                        """,
                        (
                            input_path,
                            transcript_id,
                            mtime_ns,
                            size_bytes,
                            legacy_hash,
                            float(data.get("duration") or data.get("anchor_duration_s") or 0.0),
                            len(segments),
                            now,
                            now,
                            now,
                        ),
                    )
                conn.execute("RELEASE SAVEPOINT migrate_file")
                imported_metadata += 1
                repaired_segments += repaired_for_file
            except Exception as exc:
                conn.execute("ROLLBACK TO SAVEPOINT migrate_file")
                conn.execute("RELEASE SAVEPOINT migrate_file")
                failed += 1
                print(f"[migration] failed {json_path.name}: {exc}", file=sys.stderr)

        conn.execute("INSERT INTO segments_fts(segments_fts) VALUES ('optimize')")
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        transcript_db.close(conn)
    return imported_metadata, repaired_segments, failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_directory", type=Path)
    parser.add_argument("database", type=Path)
    args = parser.parse_args()
    if not args.json_directory.is_dir():
        print(f"JSON directory not found: {args.json_directory}", file=sys.stderr)
        return 2
    imported, repaired, failed = migrate(args.json_directory, args.database)
    print(f"[migration] metadata={imported} repaired_segments={repaired} failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
