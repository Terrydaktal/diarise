"""HTTP client for delegating diarise audio windows to transcription-server."""

from __future__ import annotations

import json
import os
import struct
import sys
import time
from types import SimpleNamespace
from typing import Any, Mapping
import urllib.error
import urllib.request

DEFAULT_SERVER_URL = "http://127.0.0.1:5001"
SEGMENTS_ENVELOPE_MIME = "application/vnd.assistant-transcription.envelope"
RETRYABLE_HTTP_CODES = {429, 502, 503, 504}


def normalize_server_url(raw_url: str) -> str:
    url = raw_url.strip().rstrip("/")
    for suffix in ("/transcribe_segments", "/transcribe_raw", "/health"):
        if url.endswith(suffix):
            url = url[: -len(suffix)].rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = f"http://{url}"
    return url


def probe_server(base_url: str, timeout_s: float = 2.0) -> dict[str, Any] | None:
    """Return /health payload if server is reachable and supports /transcribe_segments."""
    url = f"{normalize_server_url(base_url)}/health"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict) or not payload.get("ok"):
        return None
    endpoints = payload.get("endpoints")
    if not isinstance(endpoints, list) or "/transcribe_segments" not in endpoints:
        return None
    return payload


def resolve_server_url(
    server_arg: str,
    *,
    probe_timeout_s: float = 2.0,
    expected_whisper_model: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve a required segment server, checking the model in automatic mode."""
    raw = server_arg.strip() or "auto"
    if raw.lower() == "local":
        raise RuntimeError("In-process Whisper was removed. Start transcription-server or pass --server URL.")
    auto = raw.lower() == "auto"
    if auto:
        env_url = os.environ.get("DIARISE_TRANSCRIPTION_SERVER", "").strip()
        raw = env_url if env_url and env_url.lower() not in {"auto", "local"} else DEFAULT_SERVER_URL

    normalized = normalize_server_url(raw)
    health = probe_server(normalized, timeout_s=probe_timeout_s)
    if health is None:
        raise RuntimeError(
            f"Transcription server at {normalized} is unreachable or does not support "
            "/transcribe_segments. Start transcription-server, forward it via ssh -L, "
            "or pass --server URL."
        )
    if auto and expected_whisper_model is not None and (
        health.get("backend") != "faster-whisper" or health.get("model") != expected_whisper_model
    ):
        raise RuntimeError(
            f"Transcription server at {normalized} is running {health.get('backend')} "
            f"with model {health.get('model')}, not faster-whisper {expected_whisper_model}. "
            "Start the requested model or pass --server URL to select that server's configured model."
        )
    return normalized, health


def encode_envelope(options: Mapping[str, Any], audio_bytes: bytes) -> bytes:
    header_bytes = json.dumps(dict(options), separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(header_bytes)) + header_bytes + audio_bytes


def transcribe_segments_remote(
    base_url: str,
    audio_path: str,
    options: Mapping[str, Any],
    *,
    timeout_s: float = 300.0,
    max_retries: int = 4,
) -> tuple[list[SimpleNamespace], SimpleNamespace]:
    """POST one audio window to /transcribe_segments with exponential retry on transient errors."""
    endpoint = f"{normalize_server_url(base_url)}/transcribe_segments"
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    body = encode_envelope(options, audio_bytes)

    last_error: BaseException | None = None
    attempts = max(1, int(max_retries) + 1)
    for attempt in range(attempts):
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Content-Type": SEGMENTS_ENVELOPE_MIME,
                "Content-Length": str(len(body)),
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
                raw = resp.read().decode("utf-8")
            payload = json.loads(raw)
            if not isinstance(payload, dict) or not isinstance(payload.get("segments"), list):
                raise RuntimeError(f"Invalid /transcribe_segments response: {raw[:200]}")
            segments = [
                SimpleNamespace(
                    start=float(seg.get("start", 0.0)),
                    end=float(seg.get("end", 0.0)),
                    text=str(seg.get("text", "")),
                )
                for seg in payload["segments"]
                if isinstance(seg, dict)
            ]
            info = SimpleNamespace(
                language=payload.get("language"),
                language_probability=payload.get("language_probability"),
                backend=payload.get("backend"),
                model=payload.get("model"),
                device=payload.get("device"),
                timestamp_source=payload.get("timestamp_source"),
                duration=None,
            )
            return segments, info
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass
            if exc.code in RETRYABLE_HTTP_CODES and attempt + 1 < attempts:
                last_error = exc
            else:
                raise RuntimeError(
                    f"Transcription server HTTP {exc.code} at {endpoint}: {err_body or exc.reason}"
                ) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            last_error = exc
            if attempt + 1 >= attempts:
                raise RuntimeError(
                    f"Transcription server request failed after {attempts} attempts ({endpoint}): {exc}"
                ) from exc

        delay_s = min(15.0, float(2**attempt))
        print(
            f"[server] transient error ({last_error}); retrying in {delay_s:g}s "
            f"(attempt {attempt + 2}/{attempts})",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(delay_s)

    raise RuntimeError(f"Transcription server failed: {last_error}")
