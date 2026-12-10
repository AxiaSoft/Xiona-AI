# 08 — Image Generation Engine

**Source:** `src/xiona/multimodal/image_engine.py`
**Primary class:** `ImageGenerationEngine(XionaComponent, BaseImageEngine)`
**Status on reference VM:** ⚠️ **Unavailable** (`diffusers` not installed; no local diffusion checkpoint on a 2 GB VM). Style prompt compiler is available.

## Responsibility
Local text-to-image, image-to-image, and inpainting/editing via HuggingFace Diffusers pipelines—completely independent of the language model, gated by hardware profile and local RAM.

## Public Interface
```python
image = ImageGenerationEngine(settings, hardware, path_guard)
ok, reason = image.availability() -> tuple[bool, str]
ckpts = image.list_local_checkpoints() -> list[Path]
result = image.generate(
    prompt: str,
    negative_prompt: str = "",
    width: int = 512, height: int = 512,
    steps: int = 4, guidance_scale: float = 0.0,
    seed: int | None = None,
    style: str = "none",                  # STYLE_PRESETS keys
    model_dir: str | None = None,
    init_image: Path | None = None,       # -> img2img
    mask_image: Path | None = None,       # (with init_image) -> inpaint
    strength: float = 0.75,
    output_path: Path | None = None,
    allow_low_end_override: bool = False,
) -> dict
image.unload()
image.stop()
```

## Capabilities & Safety Gates
- **Modes:** `text2img` (`AutoPipelineForText2Image`), `img2img` (`AutoPipelineForImage2Image`, `strength` clamped to `[0.05, 1.0]`), `inpaint` (`AutoPipelineForInpainting`, RGB base + grayscale mask where white = repaint). Mask without a base image raises a clean `ValueError` (HTTP 422).
- **Style compiler (`STYLE_PRESETS`):** appends curated positive suffixes and negative prompts for photorealism, cinematic, illustration, anime, technical sketch, etc. (`GET /api/v1/multimodal/styles`). Always available even without weights.
- **Profile-aware resolution:** dimensions aligned to multiples of 8 and capped by `ProfileSpec.image_max_side`:
  - Profile A: image generation **disabled by default** (`MemoryError` → HTTP 507) unless `allow_low_end_override=true`, which caps to **≤ 256 px** CPU generation.
  - Profile B: up to 512–768 px; Profile C: up to 1024+ px (GPU offload when available).
- **Reproducibility:** explicit `seed` (or generated CPU seed recorded in metadata); outputs written as PNG to `data/artifacts/images/` and served at `/artifacts/images/...` with full generation metadata.
- **Path safety:** `model_dir`, `init_image`, and `mask_image` all pass through `PathGuard.resolve`. Browser uploads use `POST /api/v1/multimodal/upload-image` (≤ 20 MB, PNG/JPG/WEBP only).
- **Honesty:** never returns placeholder images; unavailable engines return HTTP 503 with the exact missing dependency/checkpoint reason.

## How to Enable Locally (≥ 8 GB RAM recommended)
```bash
pip install -e ".[image]"
# Place a local Diffusers snapshot containing model_index.json under:
#   ~/.cache/xiona/models/diffusion/sd-turbo/   (or segmind/tiny-sd for small CPU tests)
```
Example snapshot download (outside XIONA, or with `huggingface-cli`):
```bash
huggingface-cli download stabilityai/sd-turbo --local-dir ~/.cache/xiona/models/diffusion/sd-turbo
```
Then use **System & Multimodal → Image Generation** (optional base image + inpaint mask + strength slider).

## Tests
- `tests/test_api.py::test_multimodal_unavailable_returns_honest_503` verifies honest 503 behavior without weights.
- Upload & style endpoints exercised in `scripts/verify_ui.py` System panel checks.
