"""Multimodal component contracts (image generation, vision, STT, TTS)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseImageEngine(ABC):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 4,
        guidance_scale: float = 0.0,
        seed: int | None = None,
        init_image: Path | None = None,
        strength: float = 0.75,
        mask_image: Path | None = None,
        output_path: Path | None = None,
    ) -> dict[str, Any]:
        ...


class BaseVisionEngine(ABC):
    @abstractmethod
    def describe(self, image_path: Path, question: str = "Describe this image in detail.") -> dict[str, Any]:
        ...


class BaseSTTEngine(ABC):
    @abstractmethod
    def transcribe(self, audio_path: Path, language: str | None = None) -> dict[str, Any]:
        ...


class BaseTTSEngine(ABC):
    @abstractmethod
    def synthesize(self, text: str, output_path: Path, voice: str | None = None) -> dict[str, Any]:
        ...
