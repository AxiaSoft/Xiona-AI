"""Neural translation is intentionally disabled until XIONA owns a trained family model."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .registry import LanguageRegistry


class LocalTranslator:
    """Compatibility facade that fails closed instead of loading third-party weights."""

    def __init__(
        self,
        registry: LanguageRegistry,
        models_dir: Path,
        network_mode: str = "strict",
        model_id: str | None = None,
    ) -> None:
        self.registry = registry
        self.models_dir = models_dir
        self.network_mode = network_mode
        self.model_id = model_id

    @property
    def available(self) -> tuple[bool, str]:
        return False, (
            "Neural translation is disabled because no XIONA-owned translation model has been trained. "
            "Third-party model weights are not loaded or downloaded."
        )

    def translate(
        self, text: str, source_lang: str, target_lang: str, max_length: int = 512
    ) -> dict[str, Any]:
        raise RuntimeError(self.available[1])
