"""Run one archive recording through the local aimgr on ai."""

import argparse
import json
from pathlib import Path
import socket
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / "managed"))
import server_client
from common import identity, load, now, save, settings_for, sha, signature_matches, validate_payload

BACKEND_VALIDATED = False


def main():
    global BACKEND_VALIDATED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--index", type=int, required=True)
    args = parser.parse_args()
    if socket.gethostname().split(".")[0] != "ai":
        raise RuntimeError("GPU transcription may only run on ai")
    config = load(args.run / "config.json")
    row = load(args.run / "manifest.json")["files"][args.index]
    settings = settings_for(row)
    audio = Path(row["source_path"])
    folder = args.run / "results" / row["filename"]
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / "transcript.json"
    if result_path.exists():
        validate_payload(load(result_path), row)
        print(f"[resume] Reusing completed remote result: {row['filename']}", flush=True)
        return
    assert signature_matches(row), "Original recording changed after queue creation"
    root = Path(config["benchmark_root"])
    for name in ("diarise.py", "server_client.py"):
        if sha(args.run / "managed" / name) != config["managed_code_sha256"][name]:
            raise RuntimeError("Unexpected managed archive client revision")
    import diarise as production

    url, info = server_client.resolve_server_url(server_client.DEFAULT_SERVER_URL)
    if not info.get("managed") or info["backend"] != "faster-whisper" or info["model"] != settings["model_name"]:
        raise RuntimeError("Expected managed Whisper large-v3")
    # Device placement belongs to aimgr. Preserve the original manifest identity.
    settings.pop("device")
    settings.pop("compute_type")
    settings.update(server_url=url, server_info=info, server_timeout_s=900)
    dataset = root / "datasets/whisper-20261109/vandam-eval"
    baseline = root / "results/whisper-20261109/whisper-production"
    control = json.loads((dataset / "manifest.jsonl").read_text().splitlines()[0])
    control_audio = dataset / "audio" / Path(control["audio"]).name
    prior_folder = baseline / Path(load(baseline / "current.json")["folder"]).name
    expected = next(json.loads(line)["text"] for line in (prior_folder / "dev.jsonl").read_text().splitlines()
                    if json.loads(line)["id"] == control["id"])
    production.whisper_transcribe_to_files(
        input_path=str(control_audio), out_prefix=str(folder / "control"),
        log_every_s=0, section_minutes=0, **settings)
    control_result = load(folder / "control.json")
    text = " ".join(segment["text"].strip() for segment in control_result["segments"] if segment["text"].strip())
    if not text or text != expected:
        save(folder / "control-failure.json", {"expected": expected, "actual": text})
        print("[fatal] Known-speech output differs from the validated baseline", flush=True)
        raise SystemExit(70)
    print("[control] Known-speech output matches the validated baseline", flush=True)
    BACKEND_VALIDATED = True
    started = time.monotonic()
    progress_path = folder / "progress.json"

    def progress(seconds, segments):
        save(progress_path, {"status": "transcribing", "source": row["source_path"],
                            "progress_seconds": seconds, "total_seconds": row["duration_s"],
                            "segments": segments, "updated_at": now()})
        print(f"[checkpoint] {seconds / 3600:.2f}h / {row['duration_s'] / 3600:.2f}h; segments={segments}", flush=True)

    print(f"[start] {row['filename']}; {row['duration_s'] / 3600:.2f} source hours; "
          f"batch_size={settings['batch_size']} beam_size={settings['beam_size']}", flush=True)
    production.whisper_transcribe_to_files(
        input_path=str(audio), anchor_file=str(audio), reported_input=row["source_path"],
        out_prefix=str(folder / "transcript"), log_every_s=300, section_minutes=0,
        checkpoint_callback=progress,
        extra_payload={"anchor_file": row["source_path"], "anchor_time": row["anchor_time"],
                       "anchor_time_src": row["anchor_time_src"],
                       "archive_resume_identity": identity(row),
                       "remote_execution": {"host": "ai", "runtime": "aimgr/whisper",
                                            "code_sha256": config["managed_code_sha256"]["diarise.py"]}}, **settings)
    payload = load(result_path)
    validate_payload(payload, row)
    save(folder / "complete.json", {"status": "complete", "segments": len(payload["segments"]),
                                    "elapsed_seconds": time.monotonic() - started, "completed_at": now()})
    print(f"[complete] {row['filename']}; {len(payload['segments'])} segments", flush=True)


if __name__ == "__main__":
    try:
        main()
    except server_client.ServerUnavailable:
        print("[retry] aimgr temporarily unavailable or GPU busy", flush=True)
        raise SystemExit(75)
    except Exception as error:
        if not BACKEND_VALIDATED:
            print(f"[fatal] Backend setup/control failed: {type(error).__name__}: {error}", flush=True)
            raise SystemExit(70)
        raise
