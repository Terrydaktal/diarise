"""Tests for diarise --server delegation, window checkpointing, and retry logic."""

from __future__ import annotations

import http.server
import json
from pathlib import Path
import shutil
import sqlite3
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock
import wave

import diarise
import server_client


def _write_silent_wav(path: Path, duration_seconds: int) -> None:
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(b"\0\0" * (duration_seconds * 16000))


class _MockServerHandler(http.server.BaseHTTPRequestHandler):
    fail_once = False
    fail_after: int | None = None
    received_options: list[dict] = []
    received_sizes: list[int] = []
    received_magic: list[bytes] = []

    def log_message(self, format, *args):  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path == "/health":
            body = json.dumps(
                {
                    "ok": True,
                    "backend": "faster-whisper",
                    "model": "large-v3",
                    "device": "GPU",
                    "endpoints": ["/health", "/transcribe_raw", "/transcribe_segments"],
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        if type(self).fail_once or len(type(self).received_options) == type(self).fail_after:
            type(self).fail_once = False
            type(self).fail_after = None
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"transient busy")
            return

        header_len = struct.unpack(">I", raw[:4])[0]
        opts = json.loads(raw[4 : 4 + header_len].decode("utf-8"))
        audio = raw[4 + header_len :]
        type(self).received_options.append(opts)
        type(self).received_sizes.append(len(audio))
        type(self).received_magic.append(audio[:4])

        call_idx = len(type(self).received_options)
        body = json.dumps(
            {
                "segments": [
                    {"start": 5.0, "end": 12.0, "text": f" window {call_idx} speech"},
                ],
                "text": f"window {call_idx} speech",
                "language": "en",
                "language_probability": 0.99,
                "timestamp_source": "native",
                "backend": "faster-whisper",
                "model": "large-v3",
                "device": "GPU",
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class DiariseServerClientTests(unittest.TestCase):
    def setUp(self) -> None:
        _MockServerHandler.fail_once = False
        _MockServerHandler.fail_after = None
        _MockServerHandler.received_options = []
        _MockServerHandler.received_sizes = []
        _MockServerHandler.received_magic = []
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockServerHandler)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def test_probe_and_resolve_server_url(self) -> None:
        url, health = server_client.resolve_server_url(f"{self.base_url}/transcribe_segments")
        self.assertEqual(url, self.base_url)
        self.assertIsNotNone(health)
        self.assertEqual(health["model"], "large-v3")

        with mock.patch.dict("os.environ", {"DIARISE_TRANSCRIPTION_SERVER": self.base_url}):
            auto_url, auto_health = server_client.resolve_server_url("auto")
            self.assertEqual(auto_url, self.base_url)
            self.assertEqual(auto_health["backend"], "faster-whisper")

        with self.assertRaisesRegex(RuntimeError, "In-process Whisper was removed"):
            server_client.resolve_server_url("local")

    def test_default_discovers_aimgr_without_probing_chat_health(self) -> None:
        with mock.patch.dict("os.environ", {"DIARISE_TRANSCRIPTION_SERVER": ""}), mock.patch(
            "urllib.request.urlopen"
        ) as fetch:
            response = fetch.return_value.__enter__.return_value
            response.status = 200
            response.read.return_value = json.dumps({
                "ok": True, "managed": True, "backend": "faster-whisper",
                "model": "large-v3", "endpoints": ["/v1/transcription/segments"],
            }).encode()
            url, info = server_client.resolve_server_url("auto", expected_whisper_model="large-v3")
            self.assertEqual(url, "http://127.0.0.1:18000")
            self.assertEqual(fetch.call_args.args[0].full_url, url + "/v1/transcription/capabilities")
            self.assertTrue(info["managed"])

    def test_managed_segment_endpoint(self) -> None:
        with mock.patch("builtins.open", mock.mock_open(read_data=b"audio")), mock.patch(
            "server_client.urllib.request.urlopen", side_effect=OSError("offline")
        ) as fetch:
            with self.assertRaises((RuntimeError, OSError)):
                server_client.transcribe_segments_remote(
                    "http://127.0.0.1:18000/v1/transcription/segments", "sample", {}, max_retries=0
                )
            self.assertEqual(fetch.call_args.args[0].full_url, "http://127.0.0.1:18000/v1/transcription/segments")

    def test_auto_rejects_a_wrong_model_or_unavailable_service(self) -> None:
        with mock.patch.dict("os.environ", {"DIARISE_TRANSCRIPTION_SERVER": self.base_url}):
            with self.assertRaisesRegex(RuntimeError, "not faster-whisper medium"):
                server_client.resolve_server_url("auto", expected_whisper_model="medium")
        with mock.patch("server_client.probe_server", return_value=None):
            with self.assertRaisesRegex(server_client.ServerUnavailable, "Check aimgr"):
                server_client.resolve_server_url("auto", expected_whisper_model="large-v3")

    def test_cli_uses_server_with_archive_windows_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "audio.mp3"
            audio.touch()
            for options, expected_url, expected_minutes in (
                ([], self.base_url, 60),
                (["--whisper-model", "large"], self.base_url, 60),
                (["--server", self.base_url, "--whisper-model", "medium"], self.base_url, 60),
                (["--whisper-source-chunk-minutes", "5"], self.base_url, 5),
            ):
                with (
                    self.subTest(options=options),
                    mock.patch.object(sys, "argv", ["diarise", str(audio), *options]),
                    mock.patch.dict("os.environ", {"DIARISE_TRANSCRIPTION_SERVER": ""}),
                    mock.patch.object(server_client, "DEFAULT_SERVER_URL", self.base_url),
                    mock.patch.object(diarise, "ffprobe_duration_seconds", return_value=10.0),
                    mock.patch.object(diarise, "whisper_transcribe_to_files") as transcribe,
                ):
                    diarise.main()
                    self.assertEqual(transcribe.call_args.kwargs["server_url"], expected_url)
                    self.assertEqual(transcribe.call_args.kwargs["source_chunk_minutes"], expected_minutes)

    def test_remote_retries_on_503_and_returns_segments(self) -> None:
        _MockServerHandler.fail_once = True
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "window.flac"
            audio.write_bytes(b"fLaCfakeaudio")
            with mock.patch("server_client.time.sleep", return_value=None):
                segs, info = server_client.transcribe_segments_remote(
                    self.base_url,
                    str(audio),
                    {"language": "en", "beam_size": 4},
                    max_retries=2,
                )
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].text, " window 1 speech")
        self.assertEqual(info.model, "large-v3")
        self.assertEqual(_MockServerHandler.received_options[0]["beam_size"], 4)
        self.assertEqual(_MockServerHandler.received_sizes[0], len(b"fLaCfakeaudio"))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools required")
    def test_directory_outputs_and_skip_checks_use_server_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = root / "audio"
            outputs = root / "transcripts"
            inputs.mkdir()
            outputs.mkdir()
            _write_silent_wav(inputs / "clip.wav", 20)
            other_model = outputs / "clip_wav_whisper_medium"
            for suffix in (".txt", ".json"):
                other_model.with_suffix(suffix).write_text("previous result", encoding="utf-8")

            args = [
                "diarise", str(inputs), str(outputs), "--server", self.base_url,
                "--whisper-model", "medium", "--section-minutes", "0",
            ]
            with mock.patch.object(sys, "argv", args):
                diarise.main()
                diarise.main()

            actual = outputs / "clip_wav_whisper_large-v3.json"
            self.assertTrue(actual.is_file())
            self.assertEqual(json.loads(actual.read_text(encoding="utf-8"))["model"], "large-v3")
            self.assertEqual(other_model.with_suffix(".txt").read_text(encoding="utf-8"), "previous result")
            self.assertEqual(len(_MockServerHandler.received_options), 1)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools required")
    def test_http_batch_resumes_without_reuploading_saved_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "recording.wav"
            database = Path(tmp) / "transcripts.db"
            _write_silent_wav(audio, 130)
            args = [
                "diarise", str(audio), "--database", str(database), "--server", self.base_url,
                "--server-retries", "0", "--batched", "--batch-size", "16",
                "--whisper-source-chunk-minutes", "1", "--whisper-source-chunk-overlap-seconds", "5",
            ]
            _MockServerHandler.fail_after = 1
            with mock.patch.object(sys, "argv", args):
                with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
                    diarise.main()
                parts = Path(f"{database}.diarise-parts")
                self.assertEqual(len(list(parts.glob("*/part-*.json"))), 1)
                diarise.main()
                self.assertFalse(parts.exists())
                diarise.main()

            self.assertEqual(len(_MockServerHandler.received_options), 3)
            self.assertTrue(all(o["batched"] and o["batch_size"] == 16
                                for o in _MockServerHandler.received_options))
            with sqlite3.connect(database) as conn:
                self.assertEqual(conn.execute("SELECT status FROM transcript_jobs").fetchone(), ("complete",))
                self.assertEqual(
                    conn.execute("SELECT start_time, text FROM segments ORDER BY segment_index").fetchall(),
                    [(5.0, " window 1 speech"), (60.0, " window 2 speech"), (120.0, " window 3 speech")],
                )

    def test_windowed_transcription_delegates_to_server_without_loading_local_whisper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "long.mp3"
            audio.write_bytes(b"ID3fake")
            out_prefix = str(Path(tmp) / "out")

            def fake_extract(_src: str, dst: str, _window) -> None:
                Path(dst).write_bytes(b"fLaCwindow")

            with (
                mock.patch.object(diarise, "ffprobe_duration_seconds", return_value=150.0),
                mock.patch.object(diarise, "_extract_audio_window", side_effect=fake_extract),
                mock.patch.object(diarise, "ffmpeg_tail_decodes_ok", return_value=(True, "ok")),
            ):
                diarise.whisper_transcribe_to_files(
                    input_path=str(audio),
                    out_prefix=out_prefix,
                    anchor_file=str(audio),
                    reported_input=str(audio),
                    model_name="large-v3",
                    language="en",
                    task="transcribe",
                    beam_size=4,
                    log_every_s=0.0,
                    vad_filter=True,
                    clip_timestamps="0",
                    section_minutes=0,
                    source_chunk_minutes=1.0,
                    source_chunk_overlap_s=5.0,
                    server_url=self.base_url,
                    server_info={"backend": "faster-whisper", "model": "large-v3", "device": "GPU"},
                )

            payload = json.loads(Path(f"{out_prefix}.json").read_text(encoding="utf-8"))
            self.assertEqual(len(_MockServerHandler.received_options), 3)
            self.assertEqual(payload["transcription_server"]["url"], self.base_url)
            self.assertEqual(payload["transcription_server"]["backend"], "faster-whisper")
            self.assertEqual(len(payload["segments"]), 3)
            self.assertEqual(payload["segments"][0]["start"], 5.0)
            self.assertGreater(payload["segments"][1]["start"], 55.0)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools required")
    def test_large_unchunked_wav_is_uploaded_as_flac(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "input.wav"
            out_prefix = str(Path(tmp) / "out")
            _write_silent_wav(audio, 270)

            diarise.whisper_transcribe_to_files(
                input_path=str(audio),
                out_prefix=out_prefix,
                model_name="large-v3",
                language="en",
                task="transcribe",
                beam_size=4,
                log_every_s=0,
                vad_filter=True,
                clip_timestamps="0",
                section_minutes=0,
                source_chunk_minutes=5,
                server_url=self.base_url,
            )

            self.assertGreaterEqual(audio.stat().st_size, 8 * 1024 * 1024)
            self.assertEqual(_MockServerHandler.received_magic, [b"fLaC"])
            self.assertLess(_MockServerHandler.received_sizes[0], audio.stat().st_size)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg tools required")
    def test_legacy_timeline_map_transcribes_on_condensed_clock_and_exports_original_times(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            condensed = directory / "condensed.wav"
            original = directory / "original.wav"
            report = directory / "timeline.json"
            out_prefix = str(directory / "out")
            _write_silent_wav(condensed, 130)
            _write_silent_wav(original, 300)
            report.write_text(json.dumps({
                "input": str(original),
                "timeline_map": {"chunks": [
                    {"condensed_start": 0, "condensed_end": 12, "orig_start": 10, "orig_end": 22},
                    {"condensed_start": 12, "condensed_end": 130, "orig_start": 100, "orig_end": 218},
                ]},
            }), encoding="utf-8")
            with mock.patch.object(sys, "argv", [
                "diarise", str(condensed), "--server", self.base_url,
                "--timeline-map", str(report), "--out-prefix", out_prefix,
                "--section-minutes", "0", "--whisper-source-chunk-minutes", "1",
                "--whisper-source-chunk-overlap-seconds", "5",
            ]):
                diarise.main()

            payload = json.loads(Path(f"{out_prefix}.json").read_text(encoding="utf-8"))
            self.assertEqual(_MockServerHandler.received_magic, [b"fLaC"] * 3)
            self.assertEqual(payload["duration"], 130)
            self.assertEqual(payload["anchor_duration_s"], 300)
            self.assertEqual(payload["anchor_file"], str(original))
            self.assertEqual(payload["timeline_map"], str(report))
            self.assertEqual(
                [(row["start"], row["end"]) for row in payload["segments_condensed"]],
                [(5, 12), (60, 67), (120, 127)],
            )
            self.assertEqual(
                [(row["start"], row["end"]) for row in payload["segments"]],
                [(15, 22), (148, 155), (208, 215)],
            )


if __name__ == "__main__":
    unittest.main()
