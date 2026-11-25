# diarise

Single-command pipeline for long recordings:

- Speech timestamps (VAD) as JSON
- Optional condensed audio (stitch speech together)
- Whisper transcription (via `faster-whisper`) directly to SQLite, including normalized segments, metadata, FTS, and job checkpoints

Recordings and generated outputs are intentionally ignored by git (see `.gitignore`).

## Requirements

- `ffmpeg` + `ffprobe` in `PATH`
- Python 3.12+

Python packages (install into a venv):

- `numpy`
- `torch` + `torchaudio` 2.11 CUDA 12.8 (Silero VAD path)
- `webrtcvad` (WebRTC VAD)
- `faster-whisper` (Whisper via CTranslate2)
- `nvidia-cublas-cu12` (recommended for CUDA; provides `libcublas.so.12`)

## Setup

```bash
uv sync
```

Notes:

- `./diarise` is a small wrapper that runs `diarise.py` using `./.venv/bin/python` (or `./venv/bin/python`).
- It also auto-adds `.../site-packages/nvidia/*/lib` to `LD_LIBRARY_PATH` so CTranslate2 can find CUDA libs like `libcublas.so.12`.
- uv installs from the shared `/data/.cache/uv` cache using hard links. Hugging Face and Torch models use `${XDG_CACHE_HOME:-~/.cache}/huggingface` and `${XDG_CACHE_HOME:-~/.cache}/torch`; explicit `HF_HOME` and `TORCH_HOME` values take precedence.

## Quick Start (Transcribe)

Database mode is the recommended transcription path. It emits no transcript
sidecar files; the SQLite database is the durable output and resume record:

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
job; a changed recording or transcription option is processed again.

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
- Whisper device: `--whisper-device cuda` (does not fall back to CPU; pass `--whisper-device cpu` to force CPU)
- Whisper language: `--whisper-language en`
- Whisper compute type: `--whisper-compute-type float16` (CPU falls back to `int8`)
- faster-whisper internal VAD filter: enabled
- Whisper VAD threshold: `--whisper-vad-threshold 0.5`
- Whisper VAD min silence: `--whisper-vad-min-silence-ms 1000`
- Whisper VAD speech pad: `--whisper-vad-speech-pad-ms 400`
- Whisper chunk length: `--whisper-chunk-length 30`
- Source decode window: `--whisper-source-chunk-minutes 60`
- Source decode overlap: `--whisper-source-chunk-overlap-seconds 30`
- Sectioned transcript bins: `--section-minutes 30` (set `0` to disable)

Use a different model (e.g. `small`):

```bash
./diarise Recording.mp3 --whisper-model small
```

Use Whisper large turbo (faster-whisper name is `large-v3-turbo`; `large-turbo` is an alias):

```bash
./diarise Recording.mp3 --whisper-model large-turbo
```

Force CPU:

```bash
./diarise Recording.mp3 --whisper-device cpu --whisper-compute-type int8
```

Disable sectioned output:

```bash
./diarise Recording.mp3 --section-minutes 0
```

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
overlapping one-hour windows. Segment timestamps are shifted back onto the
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

## Condensed Audio

Condense with the older full pipeline (prepass + Silero VAD + render) by providing an output path:

```bash
./diarise Recording.mp3 Recording_condensed.m4a --report-json Recording_report.json
```

Or render condensed audio from an existing VAD JSON:

```bash
./diarise Recording.mp3 Recording_condensed.m4a --condense-from-json Recording_webrtc_vad.json
```

`--condense-from-json` preserves the input sample rate and channel count in the output.

## Progress

- `--timestamps-only` prints VAD progress in hours processed.
- Whisper transcription prints progress approximately by decoded segment end time. Control frequency with `--whisper-log-every` (set `0` to disable).

## Repository Notes

- Hugging Face and Torch downloads use the global user caches rather than repository-local copies.
- If CUDA is not usable on your machine, use `--whisper-device cpu`.
- Timestamped/sectioned transcript anchoring uses the earliest available file timestamp from `stat` (Access/Modify/Change/Birth) on the original input audio file,
  and treats it as the end-of-recording timestamp (computes start time as `anchor - duration`).
- Anchor metadata is written into `*_whisper_*.json` as `anchor_file`, `anchor_time`, `anchor_time_src`, and `anchor_time_assumed=end_of_recording`.
