"""Memory and embedding contracts."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
import numpy as np

from .types import MemoryKind, MemoryStatus, RetrievedMemory


class BaseEmbedder(ABC):
    model_name: str = "base"
    dimension: int = 0
    is_semantic_neural: bool = False

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized float32 array of shape (len(texts), dimension)."""
        ...


class BaseMemoryEngine(ABC):
    @abstractmethod
    def remember(
        self,
        content: str,
        kind: MemoryKind,
        status: MemoryStatus = MemoryStatus.APPROVED,
        session_id: str | None = None,
        language: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        ...

    @abstractmethod
    def retrieve(
        self,
        query: str,
        k: int = 5,
        kinds: list[MemoryKind] | None = None,
        session_id: str | None = None,
    ) -> list[RetrievedMemory]:
        ...

    @abstractmethod
    def forget(self, memory_id: str) -> bool:
        ...

    @abstractmethod
    def set_status(self, memory_id: str, status: MemoryStatus) -> bool:
        ...
