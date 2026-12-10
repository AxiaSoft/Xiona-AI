# 10 — Text-to-Speech Engine (TTS)

**Source:** `src/xiona/multimodal/tts_engine.py`
**Primary class:** `TextToSpeechEngine(XionaComponent, BaseTTSEngine)`
**Status on reference VM:** ⚠️ **Unavailable** (no local Piper `.onnx` voices installed)

## Responsibility
Local neural speech synthesis using Piper ONNX voices—lightweight enough to run faster than real time on low-end CPUs, fully offline, with no cloud TTS keys.

## Public Interface
```python
tts = TextToSpeechEngine(settings)
voices = tts.list_voices() -> list[dict]     # scans ~/.cache/xiona/models/voices/*.onnx(.json)
ok, reason = tts.availability() -> tuple[bool, str]
result = tts.synthesize(
    text: str, output_path: Path, voice: str | None = None, length_scale: float = 1.0
) -> dict
# result: output_path/url, voice, sample_rate, audio_duration_seconds, synthesis_seconds, realtime_factor
```

## Backend Resolution Order
1. **`piper` Python package (`piper-tts`):** loads `PiperVoice.load(<voice>.onnx, config_path=<voice>.onnx.json)` and synthesizes PCM WAV directly in-process.
2. **`piper` CLI binary:** invokes `piper --model <voice>.onnx --config <voice>.onnx.json --length-scale <s> --output_file <out.wav>` with UTF-8 text on stdin.

- `length_scale` (`0.2 < s ≤ 4.0`; > 1.0 slows speech, < 1.0 speeds it up).
- Output artifacts are saved under `data/artifacts/audio/` and served at `/artifacts/audio/...`; the web UI renders a native `<audio controls>` player.
- If no `<voice>.onnx` + `<voice>.onnx.json` pair exists in `models_dir/voices`, availability is `False` and requests return honest **503**.

## How to Enable Locally
```bash
pip install piper-tts    # or install the standalone piper binary on PATH
mkdir -p ~/.cache/xiona/models/voices
# Download any voice pair from rhasspy/piper-voices, e.g. English (en_US-lessac-medium)
# or German (de_DE-thorsten-medium): place BOTH files together:
#   ~/.cache/xiona/models/voices/de_DE-thorsten-medium.onnx
#   ~/.cache/xiona/models/voices/de_DE-thorsten-medium.onnx.json
```
_Note: Piper's official voice catalog is strongest for English/German/French/Spanish/etc.; Persian/Arabic coverage depends on community ONNX voices—XIONA lists only voices actually present on disk._

## Tests & Verification
- `GET /api/v1/multimodal/voices` returns `{"voices": []}` honestly when empty.
- UI synthesize flow wired in `SystemPanel`; unavailable runtime raises 503 rather than silent/empty audio.
