"""Chat (sync + SSE streaming + cancellation) and conversation session routes."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from xiona.core.orchestrator import ChatTurnRequest, XionaCore
from ..deps import CancellationRegistry, get_cancellations, get_core
from ..schemas import CancelRequest, ChatRequestBody

router = APIRouter(tags=["chat"])


def _to_turn(body: ChatRequestBody) -> ChatTurnRequest:
    return ChatTurnRequest(
        message=body.message,
        session_id=body.session_id,
        language=body.language,
        params=body.params,
        use_memory=body.use_memory,
        memory_kinds=[k.value for k in body.memory_kinds] if body.memory_kinds else None,
        memory_top_k=body.memory_top_k,
        approved_for_learning=body.approved_for_learning,
        auto_load_model=body.auto_load_model,
        system_override=body.system_override,
    )


@router.post("/chat")
async def chat_sync(
    body: ChatRequestBody,
    core: XionaCore = Depends(get_core),
    cancels: CancellationRegistry = Depends(get_cancellations),
) -> dict[str, Any]:
    key = body.request_id or body.session_id or "sync-default"
    ev = cancels.register(key)
    try:
        return await asyncio.to_thread(core.chat, _to_turn(body), ev)
    finally:
        cancels.release(key)


@router.post("/chat/stream")
async def chat_stream(
    body: ChatRequestBody,
    core: XionaCore = Depends(get_core),
    cancels: CancellationRegistry = Depends(get_cancellations),
) -> StreamingResponse:
    import uuid

    key = body.request_id or uuid.uuid4().hex
    ev = cancels.register(key)
    if body.session_id:
        cancels.register(f"session:{body.session_id}")

    async def event_source():
        try:
            yield f"event: request_id\ndata: {json.dumps({'request_id': key})}\n\n"
            async for item in core.chat_stream(_to_turn(body), ev):
                yield f"event: {item['event']}\ndata: {json.dumps(item['data'], ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            ev.set()
            raise
        finally:
            cancels.release(key)
            if body.session_id:
                cancels.release(f"session:{body.session_id}")

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/cancel")
def cancel_generation(
    body: CancelRequest, cancels: CancellationRegistry = Depends(get_cancellations)
) -> dict[str, Any]:
    hit = False
    if body.request_id:
        hit = cancels.cancel(body.request_id) or hit
    if body.session_id:
        hit = cancels.cancel(f"session:{body.session_id}") or hit
        hit = cancels.cancel(body.session_id) or hit
    return {"cancelled": hit}


@router.get("/sessions")
def list_sessions(limit: int = 50, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    return {"sessions": core.memory.list_sessions(limit=limit)}


@router.get("/sessions/{session_id}/messages")
def session_messages(
    session_id: str, limit: int = 500, core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "context": {
            **{
                k: ([m.model_dump() for m in v] if k == "messages" else v)
                for k, v in core.memory.get_short_term(session_id).items()
            }
        },
        "messages": core.memory.get_session_messages(session_id, limit=limit),
    }


@router.delete("/sessions/{session_id}")
def delete_session(
    session_id: str, delete_memories: bool = True, core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    deleted = core.memory.delete_session(session_id, delete_memories=delete_memories)
    if not deleted:
        raise KeyError(f"Session '{session_id}' not found")
    return {"deleted": True, "session_id": session_id}


@router.post("/sessions/{session_id}/summarize")
def summarize_session(session_id: str, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    return core.memory.summarize_session(session_id, keep_recent_messages=4)
