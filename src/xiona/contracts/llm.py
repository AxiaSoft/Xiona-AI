"""Language model backend interface (llama.cpp GGUF, XIONA PyTorch, ONNX)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from typing import Any

from .types import ChatMessage, GenerationParams, GenerationResult


class BaseLanguageBackend(ABC):
    """A loaded (or loadable) text-generation runtime."""

    backend_name: str = "base"

    @abstractmethod
    def load(self, model_path: str, **options: Any) -> dict[str, Any]:
        """Load weights into memory. Returns load metadata (context, quant, load time)."""
        ...

    @abstractmethod
    def unload(self) -> None:
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        ...

    @abstractmethod
    def tokenize(self, text: str, add_special: bool = False) -> list[int]:
        ...

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        ...

    @abstractmethod
    def generate(
        self,
        prompt: str,
        params: GenerationParams,
        stop_event: Any | None = None,
    ) -> GenerationResult:
        ...

    @abstractmethod
    def stream(
        self,
        prompt: str,
        params: GenerationParams,
        stop_event: Any | None = None,
    ) -> Iterator[str]:
        """Yield decoded text deltas. Implementations must handle multibyte UTF-8 safely."""
        ...


class BaseReasoningEngine(ABC):
    @abstractmethod
    def plan(self, query: str, context: list[str], max_passes: int) -> list[str]:
        ...
