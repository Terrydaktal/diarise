from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import diarise


class SourceAudioWindowTests(unittest.TestCase):
    def test_windows_cover_each_core_once_and_overlap_extraction(self) -> None:
        windows = diarise._source_audio_windows(9_100.0, 3_600.0, 15.0)

        self.assertEqual(len(windows), 3)
        self.assertEqual((windows[0].core_start, windows[0].core_end), (0.0, 3_600.0))
        self.assertEqual((windows[1].core_start, windows[1].core_end), (3_600.0, 7_200.0))
        self.assertEqual((windows[2].core_start, windows[2].core_end), (7_200.0, 9_100.0))
        self.assertEqual(windows[0].extract_end, 3_615.0)
        self.assertEqual(windows[1].extract_start, 3_585.0)
        self.assertEqual(windows[2].extract_end, 9_100.0)

        self.assertTrue(diarise._window_owns_segment(windows[0], 3_598.0, 3_600.0))
        self.assertFalse(diarise._window_owns_segment(windows[0], 3_599.0, 3_601.0))
        self.assertTrue(diarise._window_owns_segment(windows[1], 3_599.0, 3_601.0))

    def test_clip_timestamps_are_intersected_and_made_local(self) -> None:
        window = diarise._source_audio_windows(7_200.0, 3_600.0, 15.0)[1]

        local = diarise._clip_timestamps_for_window(
            [3_500.0, 3_590.0, 3_595.0, 3_610.0, 7_210.0, 7_300.0],
            window,
        )

        self.assertEqual(local, [0.0, 5.0, 10.0, 25.0])

    def test_rejects_an_overlap_that_can_consume_the_core(self) -> None:
        with self.assertRaises(ValueError):
            diarise._source_audio_windows(100.0, 60.0, 30.0)


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_round_trip_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            prefix = str(Path(temp_dir) / "recording")
            identity = {"input": "/recording.mp3", "model": "large-v3"}
            root, run_dir, digest = diarise._checkpoint_run_directory(
                out_prefix=prefix,
                database_path=None,
                identity=identity,
            )
            window = diarise._source_audio_windows(7_200.0, 3_600.0, 15.0)[0]
            path = diarise._chunk_checkpoint_path(run_dir, window)
            segments = [{"start": 2.0, "end": 3.0, "text": "hello"}]

            diarise._write_chunk_checkpoint(
                path,
                digest=digest,
                window=window,
                segments=segments,
                language="en",
                language_probability=1.0,
            )

            loaded = diarise._load_chunk_checkpoint(path, digest=digest, window=window)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["segments"], segments)
            self.assertIsNone(
                diarise._load_chunk_checkpoint(path, digest="different", window=window)
            )

            diarise._cleanup_chunk_checkpoints(root, run_dir)
            self.assertFalse(Path(run_dir).exists())
            self.assertFalse(Path(root).exists())

    def test_atomic_json_never_leaves_the_temporary_name(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "result.json"
            diarise._atomic_write_json(str(path), {"complete": True}, indent=2)

            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"complete": True})
            self.assertEqual(list(path.parent.glob("result.json.tmp.*")), [])


class TimestampWriterTests(unittest.TestCase):
    def test_absolute_segment_time_is_based_on_recording_start(self) -> None:
        anchor = datetime(2026, 1, 2, 1, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "timestamped.txt"
            with (
                mock.patch.object(diarise, "get_file_anchor_time", return_value=(anchor, "test")),
                mock.patch.object(diarise, "ffprobe_duration_seconds", return_value=3_600.0),
            ):
                diarise.write_timestamped_transcript(
                    out_path=str(output),
                    anchor_file="recording.mp3",
                    segments=[{"start": 60.0, "end": 62.0, "text": "hello"}],
                    bin_minutes=30,
                    tail_probe=(True, "ok"),
                )

            text = output.read_text(encoding="utf-8")
            self.assertIn("2026-01-02T00:01:00+00:00", text)
            self.assertNotIn("2026-01-02T01:01:00+00:00", text)


class ChunkedTranscriptionTests(unittest.TestCase):
    def test_restart_reuses_completed_source_windows(self) -> None:
        state = {"window": None, "fail_window": 1}
        first_extracts: list[int] = []
        second_extracts: list[int] = []

        class FakeModel:
            def __init__(self, *args: object, **kwargs: object) -> None:
                pass

            def transcribe(self, path: str, **kwargs: object):
                window = state["window"]
                if window.index == state["fail_window"]:
                    raise RuntimeError("simulated interruption")
                midpoint = (window.core_start + window.core_end) / 2.0
                local_midpoint = midpoint - window.extract_start
                segment = types.SimpleNamespace(
                    start=local_midpoint - 0.5,
                    end=local_midpoint + 0.5,
                    text=f" window {window.index}",
                )
                info = types.SimpleNamespace(
                    language="en",
                    language_probability=1.0,
                    duration=window.extract_end - window.extract_start,
                )
                return iter([segment]), info

        fake_faster_whisper = types.ModuleType("faster_whisper")
        fake_faster_whisper.WhisperModel = FakeModel

        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "recording.mp3"
            source.write_bytes(b"source")
            out_prefix = str(Path(temp_dir) / "transcript")

            def extract_first(input_path: str, out_path: str, window: object) -> None:
                state["window"] = window
                first_extracts.append(window.index)
                Path(out_path).write_bytes(b"window")

            common_patches = (
                mock.patch.dict(sys.modules, {"faster_whisper": fake_faster_whisper}),
                mock.patch.object(diarise, "ffprobe_duration_seconds", return_value=130.0),
                mock.patch.object(
                    diarise,
                    "get_file_anchor_time",
                    return_value=(datetime(2026, 1, 1, tzinfo=timezone.utc), "test"),
                ),
                mock.patch.object(
                    diarise,
                    "ffmpeg_tail_decodes_ok",
                    return_value=(True, "ok"),
                ),
            )
            with common_patches[0], common_patches[1], common_patches[2], common_patches[3], mock.patch.object(
                diarise, "_extract_audio_window", side_effect=extract_first
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    diarise.whisper_transcribe_to_files(
                        input_path=str(source),
                        out_prefix=out_prefix,
                        model_name="fake",
                        device="cpu",
                        compute_type="int8",
                        language="en",
                        task="transcribe",
                        beam_size=1,
                        log_every_s=0,
                        vad_filter=True,
                        clip_timestamps="0",
                        section_minutes=0,
                        source_chunk_minutes=1.0,
                        source_chunk_overlap_s=5.0,
                    )

            self.assertEqual(first_extracts, [0, 1])
            self.assertEqual(len(list(Path(temp_dir).glob("transcript.diarise-parts/*/part-*.json"))), 1)

            state["fail_window"] = None

            def extract_second(input_path: str, out_path: str, window: object) -> None:
                state["window"] = window
                second_extracts.append(window.index)
                Path(out_path).write_bytes(b"window")

            with mock.patch.dict(
                sys.modules, {"faster_whisper": fake_faster_whisper}
            ), mock.patch.object(
                diarise, "ffprobe_duration_seconds", return_value=130.0
            ), mock.patch.object(
                diarise,
                "get_file_anchor_time",
                return_value=(datetime(2026, 1, 1, tzinfo=timezone.utc), "test"),
            ), mock.patch.object(
                diarise, "ffmpeg_tail_decodes_ok", return_value=(True, "ok")
            ), mock.patch.object(
                diarise, "_extract_audio_window", side_effect=extract_second
            ):
                diarise.whisper_transcribe_to_files(
                    input_path=str(source),
                    out_prefix=out_prefix,
                    model_name="fake",
                    device="cpu",
                    compute_type="int8",
                    language="en",
                    task="transcribe",
                    beam_size=1,
                    log_every_s=0,
                    vad_filter=True,
                    clip_timestamps="0",
                    section_minutes=0,
                    source_chunk_minutes=1.0,
                    source_chunk_overlap_s=5.0,
                )

            self.assertEqual(second_extracts, [1, 2])
            payload = json.loads(Path(f"{out_prefix}.json").read_text(encoding="utf-8"))
            self.assertEqual([segment["text"] for segment in payload["segments"]], [
                " window 0",
                " window 1",
                " window 2",
            ])
            self.assertFalse(Path(f"{out_prefix}.diarise-parts").exists())


if __name__ == "__main__":
    unittest.main()
