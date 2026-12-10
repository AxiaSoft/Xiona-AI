"""System, hardware, capability matrix, language & translation routes."""
from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends

from xiona import __version__
from xiona.core.orchestrator import XionaCore
from ..deps import get_core
from ..schemas import DetectLanguageBody, ProfileOverrideBody, TranslateBody

router = APIRouter(tags=["system"])


@router.get("/system/status")
def system_status(core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    core.hardware.refresh()
    hw = core.hardware.snapshot
    ap = core.hardware.active_profile
    return {
        "name": "XIONA AI",
        "version": __version__,
        "started": core._started,
        "uptime_seconds": round(time.time() - core._started_at, 1) if getattr(core, "_started_at", None) else 0.0,
        "network_mode": core.settings.network_mode,
        "auth_enabled": bool(core.settings.api_token),
        "hardware": hw.model_dump(),
        "profile": ap.model_dump(),
        "models": core.models.status(),
        "memory": core.memory.stats(),
    }


@router.get("/system/capabilities")
def system_capabilities(core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    caps = core.full_capabilities()
    return {
        "capabilities": [c.model_dump() for c in caps],
        "available_count": sum(1 for c in caps if c.available),
        "total_count": len(caps),
    }


@router.get("/system/health")
def system_health(core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    reports = [r.model_dump() for r in core.full_health()]
    worst = "ok"
    if any(r["status"] == "unavailable" for r in reports):
        worst = "degraded"  # optional multimodal engines may be unavailable by design
    if any(r["status"] == "degraded" for r in reports):
        worst = "degraded"
    return {"status": worst, "reports": reports}


@router.post("/system/profile")
def override_profile(
    body: ProfileOverrideBody, core: XionaCore = Depends(get_core)
) -> dict[str, Any]:
    core.settings.profile_override = body.profile
    core.hardware.full_probe(body.profile)
    return {"profile": core.hardware.active_profile.model_dump()}


@router.get("/system/events")
def recent_events(limit: int = 50, prefix: str | None = None, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    events = core.bus.recent(limit=min(max(limit, 1), 256), prefix=prefix)
    return {
        "events": [
            {"topic": e.topic, "timestamp": e.timestamp, "source": e.source, "payload": e.payload}
            for e in events
        ]
    }


@router.get("/system/languages")
def list_languages(core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    langs = [li.model_dump() for li in core.multilingual.registry.all_curated()]
    return {
        "iso_639_1_codes_supported": 184,
        "tier_1": core.multilingual.registry.priority_codes(),
        "curated": langs,
    }


@router.post("/system/detect-language")
def detect_language(body: DetectLanguageBody, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    return core.multilingual.detect(body.text).model_dump()


@router.post("/system/translate")
def translate(body: TranslateBody, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    return core.multilingual.translator.translate(body.text, body.source_lang, body.target_lang)


@router.get("/system/audit")
def audit_log(limit: int = 50, core: XionaCore = Depends(get_core)) -> dict[str, Any]:
    return {"entries": core.memory.audit.recent(limit=min(max(limit, 1), 500))}
