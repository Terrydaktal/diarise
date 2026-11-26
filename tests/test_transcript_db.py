from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import migrate_transcript_database
import transcript_db


def _payload(source: Path, text: str) -> dict[str, object]:
    return {
        "input": str(source),
        "model": "large-v3",
        "anchor_time": "2026-01-01T00:00:00+00:00",
        "anchor_duration_s": 10.0,
        "duration": 10.0,
        "segments": [{"start": 1.0, "end": 2.0, "text": text}],
    }


class TranscriptDatabaseTests(unittest.TestCase):
    def test_only_completed_jobs_can_be_reused_across_inference_routes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "original.mp3"
            source.write_bytes(b"fake audio")
            conn = transcript_db.connect(str(Path(temp_dir) / "transcripts.db"))
            original = {"model": "large-v3", "beam_size": 4}
            remote = {**original, "server_backend": "faster-whisper"}
            try:
                self.assertTrue(transcript_db.begin_job(
                    conn, str(source), model_name="large-v3", options=original,
                ))
                self.assertTrue(transcript_db.begin_job(
                    conn, str(source), model_name="large-v3", options=remote,
                    equivalent_completed_options=original,
                ))
                transcript_db.store_transcript(
                    conn, _payload(source, "complete transcript"), source_path=str(source),
                    options=remote,
                )
                self.assertFalse(transcript_db.begin_job(
                    conn, str(source), model_name="large-v3", options=original,
                    equivalent_completed_options=remote,
                ))
                changed = {**original, "beam_size": 5}
                self.assertTrue(transcript_db.begin_job(
                    conn, str(source), model_name="large-v3", options=changed,
                    equivalent_completed_options={**changed, "server_backend": "faster-whisper"},
                ))
            finally:
                transcript_db.close(conn)

    def test_failure_preserves_the_resumable_stage_and_state(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "recording.mp3"
            source.write_bytes(b"audio")
            conn = transcript_db.connect(str(Path(temp_dir) / "transcripts.db"))
            try:
                self.assertTrue(
                    transcript_db.begin_job(
                        conn,
                        str(source),
                        model_name="large-v3",
                        options={"beam_size": 4},
                    )
                )
                transcript_db.checkpoint(
                    conn,
                    str(source),
                    stage="transcribing",
                    progress_seconds=3.0,
                    state={"vad_keep": [[1.0, 2.0]]},
                )
                transcript_db.fail_job(conn, str(source), "interrupted")

                checkpoint = transcript_db.get_checkpoint(conn, str(source))
                self.assertEqual(checkpoint["stage"], "transcribing")
                self.assertEqual(checkpoint["state"], {"vad_keep": [[1.0, 2.0]]})
            finally:
                transcript_db.close(conn)

    def test_legacy_database_can_search_existing_segments_and_store_new_transcripts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            database = Path(temp_dir) / "legacy.db"
            legacy = sqlite3.connect(database)
            legacy.executescript(
                """
                CREATE TABLE transcripts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT UNIQUE NOT NULL,
                    mtime INTEGER
                );
                CREATE TABLE segments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    transcript_id INTEGER NOT NULL,
                    start_time REAL,
                    end_time REAL,
                    text TEXT
                );
                INSERT INTO transcripts(filename) VALUES ('legacy.json');
                INSERT INTO segments(transcript_id, start_time, end_time, text)
                    VALUES (1, 0, 1, 'legacy searchable words');
                """
            )
            legacy.commit()
            legacy.close()

            conn = transcript_db.connect(str(database))
            try:
                matches = conn.execute(
                    "SELECT count(*) FROM segments_fts WHERE segments_fts MATCH 'searchable'"
                ).fetchone()[0]
                self.assertEqual(matches, 1)

                source = Path(temp_dir) / "new.mp3"
                source.write_bytes(b"audio")
                payload = _payload(source, "new searchable words")
                transcript_db.store_transcript(conn, payload, source_path=str(source), options={})

                row = conn.execute(
                    "SELECT anchor_time FROM transcripts WHERE input = ?", (str(source),)
                ).fetchone()
                self.assertEqual(row["anchor_time"], payload["anchor_time"])
            finally:
                transcript_db.close(conn)


class MigrationTests(unittest.TestCase):
    def test_bad_file_rolls_back_without_discarding_other_imports(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            json_dir = root / "json"
            json_dir.mkdir()
            source = root / "recording.mp3"
            source.write_bytes(b"audio")
            valid = _payload(source, "valid")
            (json_dir / "a-valid.json").write_text(json.dumps(valid), encoding="utf-8")
            invalid = dict(valid)
            invalid["input"] = str(root / "bad.mp3")
            invalid["segments"] = [{"start": 1.0, "end": 2.0, "text": "partial"}, None]
            (json_dir / "b-invalid.json").write_text(json.dumps(invalid), encoding="utf-8")
            database = root / "transcripts.db"

            imported, repaired, failed = migrate_transcript_database.migrate(
                json_dir,
                database,
            )

            self.assertEqual((imported, repaired, failed), (1, 1, 1))
            conn = transcript_db.connect(str(database))
            try:
                self.assertEqual(conn.execute("SELECT count(*) FROM transcripts").fetchone()[0], 1)
                self.assertEqual(conn.execute("SELECT count(*) FROM segments").fetchone()[0], 1)
            finally:
                transcript_db.close(conn)


class TranscriptDatabaseCollisionTests(unittest.TestCase):
    def test_equal_basenames_from_different_directories_do_not_collide(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            first = Path(temp_dir) / "one" / "recording.mp3"
            second = Path(temp_dir) / "two" / "recording.mp3"
            first.parent.mkdir()
            second.parent.mkdir()
            first.write_bytes(b"first")
            second.write_bytes(b"second")
            options = {"model": "large-v3", "beam_size": 4}

            conn = transcript_db.connect(str(Path(temp_dir) / "transcripts.db"))
            try:
                for source, text in ((first, "first"), (second, "second")):
                    self.assertTrue(
                        transcript_db.begin_job(
                            conn,
                            str(source),
                            model_name="large-v3",
                            options=options,
                        )
                    )
                    transcript_db.store_transcript(
                        conn,
                        _payload(source, text),
                        source_path=str(source),
                        options=options,
                    )

                rows = conn.execute(
                    "SELECT filename, input FROM transcripts ORDER BY input"
                ).fetchall()
                self.assertEqual(len(rows), 2)
                self.assertEqual(len({row["filename"] for row in rows}), 2)
                self.assertEqual({row["input"] for row in rows}, {str(first), str(second)})
            finally:
                transcript_db.close(conn)


if __name__ == "__main__":
    unittest.main()
