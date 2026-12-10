"""Persistent memory CRUD, approval workflow, semantic search, and maintenance routes."""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from xiona.contracts import MemoryKind, MemoryStatus
from xiona.core.orchestrator import XionaCore
from ..deps import get_core
from ..schemas import (
    MemoryCreateBody,
    MemorySearchBody,
    MemoryStatusBody,
    MemoryUpdateBody,
)

router = APIRouter(tags=["memory"])


@router.get("/memories")
def list_memories(
    kind: MemoryKind | None = None,
    status: MemoryStatus | None = None,
    session_id: str | None = None,
    query: str | None = None,
    limit: int = 100,
    offset: int = 0,
    core: XionaCore = Depends(get_core),
) -> dict[str, Any]:
    items = core.memory.list_memories(
        kind=kind, status=status, session_id=session_id, query=query, limit=limit, offset=offset
    )
    return {"memories": items, "count": len(items), "stats": core.memory.stats()}


@router.post("/memories", status_code=201)
def create_memory(body: MemoryCreateBody, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    mid = core.memory.remember(
        content=body.content,
        kind=body.kind,
        status=body.status,
        session_id=body.session_id,
        language=body.language,
        metadata=body.metadata,
    )
    return core.memory.get_memory(mid) or {"id": mid}


@router.get("/memories/{memory_id}")
def get_memory(memory_id: str, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    mem = core.memory.get_memory(memory_id)
    if mem is None:
        raise KeyError(f"Memory '{memory_id}' not found")
    return mem


@router.patch("/memories/{memory_id}")
def update_memory(
    memory_id: str, body: MemoryUpdateBody, core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    if not core.memory.update_content(memory_id, body.content):
        raise KeyError(f"Memory '{memory_id}' not found")
    return core.memory.get_memory(memory_id) or {}


@router.post("/memories/{memory_id}/status")
def set_memory_status(
    memory_id: str, body: MemoryStatusBody, core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    if not core.memory.set_status(memory_id, body.status):
        raise KeyError(f"Memory '{memory_id}' not found")
    return core.memory.get_memory(memory_id) or {}


@router.delete("/memories/{memory_id}")
def delete_memory(memory_id: str, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    if not core.memory.forget(memory_id):
        raise KeyError(f"Memory '{memory_id}' not found")
    return {"deleted": True, "id": memory_id}


@router.post("/memories/search")
def search_memories(body: MemorySearchBody, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    hits = core.memory.retrieve(body.query, k=body.k, kinds=body.kinds, session_id=body.session_id)
    return {"results": [h.model_dump() for h in hits]}


@router.post("/memories/rebuild-index")
def rebuild_index(core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    count = core.memory.rebuild_index()
    return {"reindexed": count, "stats": core.memory.stats()}
