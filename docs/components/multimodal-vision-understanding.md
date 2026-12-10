# Companion — Image Understanding Engine (Vision / VLM)

**Source:** `src/xiona/multimodal/vision_engine.py`
**Primary class:** `VisionUnderstandingEngine(XionaComponent, BaseVisionEngine)`
**Status on reference VM:** ⚠️ **Unavailable** (no local VLM `.gguf` + `mmproj` pair installed)
**Requirement mapping:** Core Capability C — *image understanding unified in one ecosystem* (pairs with [08 — Image Generation](08-image-generation-engine.md))

## Responsibility
Local visual question answering and image description using quantized multimodal GGUF models via `llama-cpp-python` chat handlers (`mmproj` vision projector). Runs independently of the text LLM so unloading/swapping chat models does not reload vision weights unnecessarily.

## Public Interface
```python
vision = VisionUnderstandingEngine(settings, path_guard)
pairs = vision.find_pairs() -> list[dict]      # discovers <vlm>.gguf + *mmproj*.gguf in models/vision/
ok, reason = vision.availability() -> tuple[bool, str]
result = vision.describe(image_path: Path, question: str = "Describe this image in detail.") -> dict
# result: text, model, prompt_tokens, generation_seconds, image_path
```

## Behavior & Safety
- Supported pairs: any `llama.cpp`-compatible VLM GGUF + its matching `*mmproj*.gguf` (e.g. Moondream2, LLaVA-v1.5 / Qwen2-VL GGUF builds supported by your `llama-cpp-python` version).
- Input paths validated through `PathGuard`; browser uploads (`POST /api/v1/multimodal/vision`, multipart `file` + `question`) accept PNG/JPG/JPEG/WEBP into `data/uploads/`.
- Uses bounded context (`n_ctx=2048`) and conservative thread counts from the hardware profile; calls `close()` on unload.
- Without local weights, returns HTTP **503** explaining exactly what pair is expected—never guesses image contents from filenames.

## How to Enable Locally (≥ 4 GB RAM recommended)
```bash
mkdir -p ~/.cache/xiona/models/vision
# Place both files in models/vision/, e.g.:
#   moondream2-text-model-f16.gguf (or Q4_K_M build) + moondream2-mmproj-f16.gguf
#   (or llava-v1.5-7b-Q4_K_M.gguf + mmproj-model-f16.gguf)
```
Then upload an image in **System & Multimodal → Image Understanding**.
