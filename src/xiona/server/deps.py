"""Shared FastAPI dependencies and per-request cancellation registry."""
from __future__ import annotations

import threading
from typing import Any

from fastapi import Request

from xiona.core.orchestrator import XionaCore


def get_core(request: Request) -> XionaCore:
    return request.app.state.core


class CancellationRegistry:
    def __init__(self) -> None:
        self._events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def register(self, key: str) -> threading.Event:
        ev = threading.Event()
        with self._lock:
            self._events[key] = ev
        return ev

    def cancel(self, key: str) -> bool:
        with self._lock:
            ev = self._events.get(key)
        if ev is not None:
            ev.set()
            return True
        return False

    def release(self, key: str) -> None:
        with self._lock:
            self._events.pop(key, None)


def get_cancellations(request: Request) -> CancellationRegistry:
    return request.app.state.cancellations


def artifact_url(core: XionaCore, path_str: str | None) -> str | None:
    if not path_str:
        return None
    from pathlib import Path

    try:
        rel = Path(path_str).resolve().relative_to(core.settings.artifacts_dir.resolve())
        return f"/artifacts/{rel.as_posix()}"
    except ValueError:
        return None


def serialize_artifact_paths(core: XionaCore, payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    if "output_path" in out:
        out["url"] = artifact_url(core, out["output_path"])
    return out
