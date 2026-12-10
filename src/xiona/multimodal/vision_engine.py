"""Vision Understanding Engine: local multimodal GGUF (LLaVA/Moondream mmproj) via llama.cpp."""
from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

from xiona.contracts import BaseVisionEngine, CapabilityStatus, HealthReport, XionaComponent
from xiona.core.config import XionaSettings
from xiona.security import AuditLog, PathGuard


class VisionUnderstandingEngine(XionaComponent, BaseVisionEngine):
    name = "vision"

    def __init__(self, settings: XionaSettings, audit: AuditLog, path_guard: PathGuard) -> None:
        super().__init__()
        self.settings = settings
        self.audit = audit
        self.guard = path_guard
        self._llm: Any = None
        self._pair_key: str | None = None

    def find_pairs(self) -> list[dict[str, str]]:
        # Arbitrary VLM/GGUF pairs are outside the XIONA family allow-list.
        return []

    def availability(self) -> tuple[bool, str]:
        return False, (
            "Vision understanding is disabled until a XIONA-owned vision model is released; "
            "third-party VLM/GGUF weights are not loaded."
        )

    def describe(self, image_path: Path, question: str = "Describe this image in detail.") -> dict[str, Any]:
        ok, reason = self.availability()
        if not ok:
            raise RuntimeError(f"Vision understanding unavailable: {reason}")
        img = self.guard.resolve(image_path, must_exist=True)
        pair = self.find_pairs()[0]
        key = f"{pair['llm']}|{pair['mmproj']}"
        if self._llm is None or self._pair_key != key:
            from llama_cpp import Llama
            from llama_cpp.llama_chat_format import Llava15ChatHandler

            if self._llm is not None and hasattr(self._llm, "close"):
                self._llm.close()
            handler = Llava15ChatHandler(clip_model_path=pair["mmproj"], verbose=False)
            self._llm = Llama(
                model_path=pair["llm"], chat_handler=handler, n_ctx=2048, n_threads=2, verbose=False
            )
            self._pair_key = key
        data_uri = "data:image/" + img.suffix.lstrip(".").lower() + ";base64," + base64.b64encode(
            img.read_bytes()
        ).decode("ascii")
        t0 = time.perf_counter()
        resp = self._llm.create_chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": question},
                    ],
                }
            ],
            max_tokens=256,
            temperature=0.2,
        )
        text = resp["choices"][0]["message"].get("content") or ""
        self.audit.record("multimodal.vision_described", details={"seconds": round(time.perf_counter() - t0, 3)})
        return {
            "text": text, "model": Path(pair["llm"]).name,
            "provenance": "EXTERNAL_PRETRAINED_VLM", "seconds": round(time.perf_counter() - t0, 3),
        }

    def capabilities(self) -> list[CapabilityStatus]:
        ok, reason = self.availability()
        return [
            CapabilityStatus(
                name="multimodal.image_understanding",
                available=ok,
                backend="llama.cpp-llava-mmproj" if ok else None,
                detail=reason,
                requires_download=False,
                install_hint="Unavailable until a XIONA-owned vision model is released.",
            )
        ]

    def health(self) -> HealthReport:
        ok, reason = self.availability()
        return HealthReport(
            component=self.name,
            status="ok" if self._llm is not None else ("degraded" if ok else "unavailable"),
            details={"available": ok, "detail": reason},
        )
