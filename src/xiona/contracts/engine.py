"""Base lifecycle contract every XIONA component implements."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from .types import CapabilityStatus, HealthReport

if TYPE_CHECKING:
    from xiona.core.events import EventBus


class XionaComponent(ABC):
    """Independent module with explicit lifecycle and honest capability reporting."""

    name: str = "component"

    def __init__(self) -> None:
        self._started = False
        self.bus: EventBus | None = None

    def attach_bus(self, bus: "EventBus") -> None:
        self.bus = bus

    async def start(self) -> None:
        self._started = True

    async def stop(self) -> None:
        self._started = False

    @abstractmethod
    def capabilities(self) -> list[CapabilityStatus]:
        ...

    @abstractmethod
    def health(self) -> HealthReport:
        ...
