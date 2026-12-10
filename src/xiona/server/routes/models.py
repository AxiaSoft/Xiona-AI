"""XIONA family checkpoint inventory and controlled local load/unload routes."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from xiona.core.orchestrator import XionaCore
from ..deps import get_core
from ..schemas import (
    ExportOnnxBody,
    ModelDownloadBody,
    ModelLoadBody,
    ModelRegisterBody,
)

router = APIRouter(tags=["models"])


@router.get("/models")
def list_models(core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    core.hardware.refresh()
    eligible = core.models.list_models()
    models = [m.model_dump() for m in eligible]
    active_id = core.models.active_model_id
    if active_id not in {model.id for model in eligible}:
        active_id = None
    return {"models": models, "active_model_id": active_id}


@router.post("/models/load/{model_id:path}")
async def load_model(
    model_id: str,
    body: ModelLoadBody | None = None,
    core: XionaCore = Depends(get_core),
) -> dict[str, Any]:
    n_ctx = body.n_ctx if body else None
    try:
        return await asyncio.to_thread(core.models.load_model, model_id, n_ctx)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@router.post("/models/unload")
async def unload_model(core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    was_loaded = await asyncio.to_thread(core.models.unload_model)
    return {"unloaded": was_loaded, "hardware": core.hardware.health().details}


@router.post("/models/download")
async def download_model(
    body: ModelDownloadBody, core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    raise HTTPException(status_code=403, detail="Third-party model downloads are disabled; only XIONA family checkpoints are permitted.")


@router.post("/models/register")
def register_external(body: ModelRegisterBody, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    raise HTTPException(status_code=403, detail="External model registration is disabled; only verified XIONA family exports are permitted.")


@router.post("/models/export-onnx")
async def export_onnx(body: ExportOnnxBody, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    from xiona.nn import export_to_onnx, quantize_onnx_int8

    desc = core.models.get_descriptor(body.model_id)
    if not desc.path or desc.backend != "torch_xiona":
        raise ValueError("ONNX export requires a XIONA-native PyTorch checkpoint.")
    info = await asyncio.to_thread(export_to_onnx, Path(desc.path))
    if body.quantize_int8:
        info["int8"] = await asyncio.to_thread(quantize_onnx_int8, Path(info["onnx_path"]))
    return info
