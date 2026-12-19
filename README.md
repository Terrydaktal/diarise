# diarise

Single-command pipeline for long recordings:

- Speech timestamps (VAD) as JSON
- Optional condensed audio (stitch speech together)
- Server-backed transcription to SQLite, including normalized segments, metadata, FTS, and job checkpoints

Recordings and generated outputs are intentionally ignored by git (see `.gitignore`).

## Requirements

- `ffmpeg` + `ffprobe` in `PATH`
- Python 3.12+

## Setup

```bash
# Server client, WebRTC VAD, and transcript/database tools
uv sync

# Add the local Silero VAD pipeline, including audio condensation
uv sync --extra silero
```

The base setup installs NumPy and WebRTC VAD. The optional `silero` extra
adds PyTorch and Torchaudio 2.11 for CUDA 12.8. Transcription models and their
runtime are installed on the transcription server, not in Diarise.

Notes:

- `./diarise` is a small wrapper that runs `diarise.py` using `./.venv/bin/python` (or `./venv/bin/python`).
- uv installs from the shared `/data/.cache/uv` cache using hard links. Optional Silero models use `${XDG_CACHE_HOME:-~/.cache}/torch` unless `TORCH_HOME` is set.

## Quick Start (Transcribe)

Database mode is the recommended transcription path. Use aimgr on
`127.0.0.1:18000` or point Diarise at another compatible server
with `--server URL`. Database mode emits no transcript sidecar files by default;
SQLite is the durable output and resume record:

```bash
. .venv/bin/activate
./diarise Recording.mp3 --database /media/lewis/1b/Clean\ Transcripts/transcripts.db
```

For a directory, omit the positional output directory:

```bash
./diarise /media/lewis/1b/Recordings --database /media/lewis/1b/Clean\ Transcripts/transcripts.db
```

The database stores the same transcript metadata and segment timestamps used by
the player. `segments_fts` is maintained by SQLite triggers, and
`transcript_jobs` records the source signature, options hash, current stage,
progress, and completion state. Re-running the same command skips a completed
job; a changed recording or transcription option is processed again. Older
completed in-process faster-whisper jobs with matching settings are also
reused. To reuse an unfinished server job's window checkpoints, keep the same
server backend, model, and window settings.

Legacy TXT/JSON/section files are opt-in:

```bash
./diarise Recording.mp3 --database transcripts.db --emit-files --out-prefix Recording_whisper_large-v3
```

For directory mode, provide the sidecar output directory before the options:

```bash
./diarise Recordings Transcripts --database transcripts.db --emit-files
```

Import existing diarise JSON files into a database without transcribing again:

```bash
./migrate_transcript_database.py Transcripts transcripts.db
```

Without `--database`, the existing file-output behavior remains available.

Defaults:

- Whisper model: `--whisper-model large-v3`
- Whisper language: `--whisper-language en`
- faster-whisper internal VAD filter: enabled
- Whisper VAD threshold: `--whisper-vad-threshold 0.5`
- Whisper VAD min silence: `--whisper-vad-min-silence-ms 1000`
- Whisper VAD speech pad: `--whisper-vad-speech-pad-ms 400`
- Whisper chunk length: `--whisper-chunk-length 30`
- Source decode window: `--whisper-source-chunk-minutes 60`
- Source decode overlap: `--whisper-source-chunk-overlap-seconds 30`
- Sectioned transcript bins: `--section-minutes 30` (set `0` to disable)

Start the server with the desired model, then select it (e.g. `small`):

```bash
./diarise Recording.mp3 --whisper-model small
```

Use Whisper large turbo (faster-whisper name is `large-v3-turbo`; `large-turbo` is an alias):

```bash
./diarise Recording.mp3 --whisper-model large-turbo
```

Disable sectioned output:

```bash
./diarise Recording.mp3 --section-minutes 0
```

## Shared GPU Server Mode (`--server`)

Diarise uses the shared aimgr SSH tunnel at `http://127.0.0.1:18000`.
It checks `/v1/transcription/capabilities` without starting a model. aimgr
queues Whisper windows, parks an idle Qwen4 when necessary and admits image
and text work when memory permits. A chat request waits for the running
window to finish. Use shorter windows for interactive workloads.

On the AI host the archive controller runs `aimgr_archive_worker.py` as
`worker.py` beside its existing `common.py`, with the pinned Diarise client in
`managed/`. It uses the same API locally and keeps the known-speech check,
source identity and controller checkpoints. VAD-only, condensation, and
transcript post-processing commands do not need a server.

```bash
# Use automatic server selection
./diarise Recording.mp3 --database transcripts.db

# Process an archive through the same tunnel
./diarise /media/lewis/1b/Recordings --database transcripts.db

# Use shorter windows when sharing the GPU with live dictation
./diarise Recording.mp3 --database transcripts.db --whisper-source-chunk-minutes 5
```

- Long-file slicing, 30 s overlap deduplication, `--bandpass`/`--prevad`, and
  SQLite job checkpoints stay in `diarise`. For long files, the client sends
  one FLAC window at a time to `/v1/transcription/segments` through aimgr
  or `/transcribe_segments` on a standalone server.
- Transcription defaults to **60-minute** source windows to preserve
  archive boundaries. Live dictation jumps ahead of queued windows but must
  wait for the current window to finish. Use
  `--whisper-source-chunk-minutes 5` for shorter waits at the cost of different
  segment boundaries and potentially lower batch throughput.
- The server client automatically retries transient network failures.
- An explicit server URL uses that server's loaded model and fails if the
  server is unavailable. To set the default URL, use
  `DIARISE_TRANSCRIPTION_SERVER=http://127.0.0.1:18000`.

## Bandpass Before Whisper (`--bandpass`)

If your recordings have lots of low-frequency rumble or high-frequency hiss, you can bandpass the audio before transcription:

```bash
./diarise Recording.mp3 --bandpass
```

This runs ffmpeg with a 2-pole highpass+lowpass (approximately 40 dB/decade rolloff) from 100-7000 Hz, then transcribes the filtered audio.
Anchoring and output filenames still refer to the original input.

## Faster Skip-Silence Transcribe (`--prevad`)

Add `--prevad` to run:

1. Dead-air prepass removal (stitch “keep” intervals into a temp file)
2. WebRTC VAD on a streamed ffmpeg concat of kept intervals (no full re-encode)
3. Map VAD intervals back to the original timeline
4. Whisper on the original input using `clip_timestamps` (disables whisper VAD)

```bash
./diarise Recording.mp3 --prevad
```

If you need to inspect intermediates:

```bash
./diarise Recording.mp3 --prevad --keep-temp
```

## Batched Transcription (`--batched`)

Enable faster-whisper’s `BatchedInferencePipeline` with `batch_size=16`:

```bash
./diarise Recording.mp3 --batched
```

It can be combined with `--prevad`:

```bash
./diarise Recording.mp3 --prevad --batched
```

Notes:

- Batched mode requires either Whisper VAD (`--whisper-vad-filter`, default) or `--prevad` (clip timestamps). If you disable VAD in batched mode, diarise will retry non-batched.
- `faster-whisper` normally decodes the full input and, in batched mode, materializes all feature tensors before yielding results. Diarise prevents duration-proportional RAM growth by feeding it bounded source windows.

## Very Long Recordings

Recordings longer than the source decode window are internally processed as
overlapping windows (one hour by default).
Segment timestamps are shifted back onto the
original recording timeline, and midpoint ownership prevents overlap from
duplicating segments. The original recording is not modified.

Each completed source window is atomically checkpointed. If the process is
interrupted, re-running the same command skips completed windows. Checkpoints
are removed only after the final files and/or database transaction complete.

```bash
./diarise Recording.mp3 \
  --whisper-source-chunk-minutes 60 \
  --whisper-source-chunk-overlap-seconds 30
```

Set `--whisper-source-chunk-minutes 0` to restore faster-whisper's whole-file
behavior. This is unsafe for very long inputs because 16 kHz decoded audio and
batched feature tensors can consume tens of gigabytes. Source windows are an
implementation detail; calendar-day exports should be derived from timestamped
segments instead of cutting or stitching the source media at midnight.

Directory mode keeps one Whisper model loaded and reuses it between recordings.

## Postprocess Section Files (`--postprocess-json`)

If you already have `*_whisper_*.json`, you can regenerate the sectioned + timestamped files without re-running Whisper:

```bash
./diarise Recording.mp3 --postprocess-json Recording_whisper_large-v3.json
```

## VAD Timestamps Only (JSON)

Write VAD keep intervals without rendering audio:

```bash
./diarise Recording.mp3 --timestamps-only --vad-backend webrtc --report-json Recording_webrtc_vad.json
```

Notes:

- `--timestamps-only` skips the dead-air prepass and audio rendering.
- Output JSON contains `vad_keep` as `[[start,end], ...]` in seconds (original timeline).
- The default Silero VAD requires the `silero` extra. The example uses WebRTC,
  which is available in the base setup.

## Condensed Audio

With the `silero` extra installed, condense using the full pipeline
(prepass + Silero VAD + render) by providing an output path:

```bash
./diarise Recording.mp3 Recording_condensed.m4a --report-json Recording_report.json
```

Or render condensed audio from an existing VAD JSON:

```bash
./diarise Recording.mp3 Recording_condensed.m4a --condense-from-json Recording_webrtc_vad.json
```

`--condense-from-json` preserves the input sample rate and channel count in the output.

For recordings already condensed by the legacy `whisper_transcribe.py` tool,
transcribe with the saved timeline report to restore original segment times:

```bash
./diarise Recording_prevad_condensed.flac --timeline-map Recording_prevad.json
```

Use `--anchor-file` if the original recording has moved, or `--diarise-report`
to anchor timestamps from a report's `input` field. These options apply to
single-file transcript exports. The JSON retains the condensed timestamps in
`segments_condensed` and writes the original timeline to `segments`.

## Progress

- `--timestamps-only` prints VAD progress in hours processed.
- Whisper transcription prints progress approximately by decoded segment end time. Control frequency with `--whisper-log-every` (set `0` to disable).

## Repository Notes

- Configure the transcription device and compute type on the server.
- Timestamped/sectioned transcript anchoring uses the earliest available file timestamp from `stat` (Access/Modify/Change/Birth) on the original input audio file,
  and treats it as the end-of-recording timestamp (computes start time as `anchor - duration`).
- Anchor metadata is written into `*_whisper_*.json` as `anchor_file`, `anchor_time`, `anchor_time_src`, and `anchor_time_assumed=end_of_recording`.
