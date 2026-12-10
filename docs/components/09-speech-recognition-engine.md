# 09 — Speech Recognition Engine (STT)

**Source:** `src/xiona/multimodal/stt_engine.py`
**Primary class:** `SpeechRecognitionEngine(XionaComponent, BaseSTTEngine)`
**Status on reference VM:** ⚠️ **Unavailable** (no local Whisper weights or runtime installed)

## Responsibility
Local audio-to-text transcription supporting multilingual speech (including Persian, Arabic, German, English, etc.) using CPU-efficient Whisper backends. No audio is ever sent to a cloud speech API.

## Public Interface
```python
stt = SpeechRecognitionEngine(settings, path_guard)
ok, reason, fw_path = stt.availability() -> tuple[bool, str, str | None]
result = stt.transcribe(audio_path: Path, language: str | None = None) -> dict
# result: text, language, language_probability, segments, backend, seconds, realtime_factor
```

## Backend Resolution Order
1. **`faster-whisper` (CTranslate2 INT8 on CPU):** looks for a local faster-whisper snapshot (e.g. `faster-whisper-tiny` / `base` / `small`) under `models_dir` / local HF cache. Uses `compute_type="int8"` and explicit `local_files_only` snapshot paths.
2. **`whisper.cpp` CLI:** uses `whisper-cli` (or legacy `main`) on `PATH` together with a local `ggml-*.bin` model (e.g. `ggml-tiny.bin`, `ggml-base.bin`); converts audio to 16 kHz mono WAV if needed.

## HTTP Boundary
`POST /api/v1/multimodal/transcribe` (`multipart/form-data`):
- Accepted formats: `.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`, `.webm`, `.opus` (≤ **50 MB**).
- Stored under `data/uploads/`; optional `language` form field pins decoding language or leaves auto-detection to Whisper.
- Returns **503** with the exact missing backend/weights reason when unavailable.

## How to Enable Locally
```bash
pip install -e ".[stt]"
huggingface-cli download Systran/faster-whisper-tiny --local-dir ~/.cache/xiona/models/whisper/faster-whisper-tiny
# Or for multilingual accuracy: Systran/faster-whisper-small
```

## Tests & Verification
- Honest 503 path covered by multimodal availability checks and `SystemPanel` UI form.
- WER benchmarking requires local Whisper weights; not fabricated on this VM (recorded as unavailable).
