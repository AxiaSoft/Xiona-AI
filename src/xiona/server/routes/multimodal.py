"""Multimodal routes: image generation, speech-to-text, text-to-speech, vision understanding."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, UploadFile

from xiona.core.orchestrator import XionaCore
from xiona.multimodal import STYLE_PRESETS
from ..deps import get_core, serialize_artifact_paths
from ..schemas import ImageGenBody, TTSBody

router = APIRouter(tags=["multimodal"])


@router.get("/multimodal/styles")
def list_styles() -> dict[str, Any]:
    return {"styles": STYLE_PRESETS}


@router.get("/multimodal/voices")
def list_voices(core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    return {"voices": core.tts.list_voices()}


@router.post("/multimodal/upload-image")
async def upload_edit_image(
    file: UploadFile = File(...), core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    """Store a base/mask image inside data/uploads so img2img & inpainting work from the browser."""
    ext = Path(file.filename or "image.png").suffix.lower() or ".png"
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        raise ValueError(f"Unsupported image format '{ext}'")
    data = await file.read()
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("Image file exceeds 20 MB limit.")
    upload_dir = core.settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / f"edit-{int(time.time() * 1000)}{ext}"
    dest.write_bytes(data)
    # Confirm the stored path passes PathGuard before returning it to callers.
    resolved = core.path_guard.resolve(dest, must_exist=True)
    return {"path": str(resolved), "bytes": len(data)}


@router.post("/multimodal/image")
async def generate_image(body: ImageGenBody, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    res = await asyncio.to_thread(
        core.image.generate,
        prompt=body.prompt,
        negative_prompt=body.negative_prompt,
        width=body.width,
        height=body.height,
        steps=body.steps,
        guidance_scale=body.guidance_scale,
        seed=body.seed,
        style=body.style,
        model_dir=body.model_dir,
        init_image=Path(body.init_image_path) if body.init_image_path else None,
        mask_image=Path(body.mask_image_path) if body.mask_image_path else None,
        strength=body.strength,
        allow_low_end_override=body.allow_low_end_override,
    )
    return serialize_artifact_paths(core, res)


@router.post("/multimodal/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    core: XionaCore = Depends(get_core),
) -> dict[str, Any]:
    ext = Path(file.filename or "audio.wav").suffix.lower() or ".wav"
    if ext not in (".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm", ".opus"):
        raise ValueError(f"Unsupported audio format '{ext}'")
    upload_dir = core.settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / f"audio-{int(time.time() * 1000)}{ext}"
    data = await file.read()
    if len(data) > 50 * 1024 * 1024:
        raise ValueError("Audio file exceeds 50 MB limit.")
    dest.write_bytes(data)
    return await asyncio.to_thread(core.stt.transcribe, dest, language)


@router.post("/multimodal/tts")
async def synthesize_speech(body: TTSBody, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    out_dir = core.settings.artifacts_dir / "audio"
    dest = out_dir / f"tts-{int(time.time() * 1000)}.wav"
    res = await asyncio.to_thread(
        core.tts.synthesize, body.text, dest, body.voice, body.length_scale
    )
    return serialize_artifact_paths(core, res)


@router.post("/multimodal/vision")
async def describe_image(
    file: UploadFile = File(...),
    question: str = Form(default="Describe this image in detail."),
    core: XionaCore = Depends(get_core),
) -> dict[str, Any]:
    ext = Path(file.filename or "image.png").suffix.lower() or ".png"
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        raise ValueError(f"Unsupported image format '{ext}'")
    upload_dir = core.settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / f"vision-{int(time.time() * 1000)}{ext}"
    dest.write_bytes(await file.read())
    return await asyncio.to_thread(core.vision.describe, dest, question)
