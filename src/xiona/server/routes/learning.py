"""Continuous learning, feedback, verified documents, datasets, training jobs & evaluations."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, UploadFile

from xiona.core.orchestrator import XionaCore
from ..deps import get_core
from ..schemas import (
    ApproveMessagesBody,
    DatasetBuildBody,
    EvaluateBody,
    FeedbackBody,
    IngestPathBody,
    KnowledgeUpdateBody,
    TrainStartBody,
    VerifyDocumentBody,
)

router = APIRouter(tags=["learning"])


@router.post("/learning/feedback")
def submit_feedback(body: FeedbackBody, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    return core.learning.feedback.submit(
        message_id=body.message_id,
        rating=body.rating,
        correction=body.correction,
        reasons=body.reasons,
        approve_for_learning=body.approve_for_learning,
    )


@router.get("/learning/feedback")
def list_feedback(limit: int = 100, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    return {"feedback": core.learning.feedback.list_feedback(limit=limit)}


@router.post("/learning/approve-messages")
def approve_messages(body: ApproveMessagesBody, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    updated = core.memory.set_learning_approval(body.message_ids, body.approved)
    return {"updated": updated, "approved": body.approved}


@router.post("/learning/documents/ingest")
async def ingest_document(
    file: UploadFile | None = File(default=None),
    verified: bool = Form(default=False),
    title: str | None = Form(default=None),
    core: XionaCore = Depends(get_core),
) -> dict[str, Any]:
    if file is None or not file.filename:
        raise ValueError("No file uploaded.")
    ext = Path(file.filename).suffix.lower()
    if ext not in core.learning.documents.SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {core.learning.documents.SUPPORTED_EXTENSIONS}")
    upload_dir = core.settings.data_dir / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    import uuid

    dest = upload_dir / f"{uuid.uuid4().hex[:10]}{ext}"
    data = await file.read()
    if len(data) > 64 * 1024 * 1024:
        raise ValueError("Uploaded document exceeds 64 MB limit.")
    dest.write_bytes(data)
    return await asyncio.to_thread(
        core.learning.documents.ingest, dest, verified, title or file.filename
    )


@router.post("/learning/documents/ingest-path")
async def ingest_path_or_text(
    body: IngestPathBody, core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    if not body.path and not body.text:
        raise ValueError("Provide either 'path' (inside allowed roots) or 'text'.")
    return await asyncio.to_thread(
        core.learning.documents.ingest, body.path or "", body.verified, body.title, body.text
    )


@router.get("/learning/documents")
def list_documents(core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    return {"documents": core.learning.documents.list_documents()}


@router.post("/learning/documents/{document_id}/verify")
def verify_document(
    document_id: str, body: VerifyDocumentBody, core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    return core.learning.documents.verify_document(document_id, body.verified)


@router.delete("/learning/documents/{document_id}")
def delete_document(document_id: str, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    deleted = core.learning.documents.delete_document(document_id)
    return {"document_id": document_id, "chunks_deleted": deleted}


@router.post("/learning/datasets/build")
async def build_dataset(
    body: DatasetBuildBody | None = None, core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    b = body or DatasetBuildBody()
    return await asyncio.to_thread(
        core.learning.datasets.build,
        b.include_conversations,
        b.include_corrections,
        b.include_documents,
        b.val_fraction,
    )


@router.get("/learning/datasets")
def list_datasets(core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    return {"datasets": core.learning.datasets.list_datasets()}


@router.post("/learning/train")
def start_training(body: TrainStartBody, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    job_id = core.learning.start_training_job(
        dataset_version=body.dataset_version,
        mode=body.mode,
        steps=body.steps,
        vocab_size=body.vocab_size,
        base_model_id=body.base_model_id,
        learning_rate=body.learning_rate,
        lora_rank=body.lora_rank,
        lora_alpha=body.lora_alpha,
        auto_promote=body.auto_promote,
        arch_overrides=body.arch_overrides,
    )
    return {"job_id": job_id, "status": "queued"}


@router.get("/learning/jobs")
def list_jobs(limit: int = 20, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    return {"jobs": core.learning.list_jobs(limit=limit)}


@router.get("/learning/jobs/{job_id}")
def get_job(job_id: str, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    job = core.learning.get_job(job_id)
    if job is None:
        raise KeyError(f"Training job '{job_id}' not found")
    return job


@router.post("/learning/jobs/{job_id}/cancel")
def cancel_job(job_id: str, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    ok = core.learning.cancel_job(job_id)
    if not ok:
        raise KeyError(f"Active job '{job_id}' not found (already finished or unknown)")
    return {"job_id": job_id, "cancelling": True}


@router.post("/learning/evaluate")
async def run_evaluations(
    body: EvaluateBody | None = None, core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    include_gen = bool(body and body.include_generation)
    return await asyncio.to_thread(core.learning.run_evaluations, include_gen)


@router.post("/learning/knowledge-update")
async def knowledge_update(
    body: KnowledgeUpdateBody, core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    return await asyncio.to_thread(
        core.learning.knowledge_update_without_retraining,
        body.text, body.title, body.verified, body.test_query,
    )
