"""Component registry: lifecycle orchestration and capability aggregation."""
from __future__ import annotations

import logging
from typing import TypeVar

from xiona.contracts import CapabilityStatus, HealthReport, XionaComponent
from .events import EventBus

logger = logging.getLogger("xiona.registry")
T = TypeVar("T", bound=XionaComponent)


class ComponentRegistry:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus
        self._components: dict[str, XionaComponent] = {}

    def register(self, component: T, name: str | None = None) -> T:
        key = name or component.name
        if key in self._components:
            raise ValueError(f"Component '{key}' already registered")
        component.name = key
        component.attach_bus(self.bus)
        self._components[key] = component
        return component

    def get(self, name: str, expected: type[T] | None = None) -> T:
        comp = self._components.get(name)
        if comp is None:
            raise KeyError(f"Component '{name}' is not registered")
        if expected is not None and not isinstance(comp, expected):
            raise TypeError(f"Component '{name}' is not a {expected.__name__}")
        return comp  # type: ignore[return-value]

    def maybe(self, name: str) -> XionaComponent | None:
        return self._components.get(name)

    def names(self) -> list[str]:
        return list(self._components.keys())

    async def start_all(self) -> None:
        for name, comp in self._components.items():
            try:
                await comp.start()
                await self.bus.publish("system.component_started", {"component": name})
            except Exception as exc:
                logger.exception("Component %s failed to start", name)
                await self.bus.publish(
                    "system.component_error", {"component": name, "error": str(exc)}
                )

    async def stop_all(self) -> None:
        for name, comp in reversed(list(self._components.items())):
            try:
                await comp.stop()
            except Exception:
                logger.exception("Component %s failed to stop cleanly", name)

    def capability_matrix(self) -> list[CapabilityStatus]:
        caps: list[CapabilityStatus] = []
        for comp in self._components.values():
            try:
                caps.extend(comp.capabilities())
            except Exception as exc:
                caps.append(
                    CapabilityStatus(
                        name=f"{comp.name}.capabilities",
                        available=False,
                        detail=f"Probe failed: {exc}",
                    )
                )
        return caps

    def health_report(self) -> list[HealthReport]:
        reports: list[HealthReport] = []
        for comp in self._components.values():
            try:
                reports.append(comp.health())
            except Exception as exc:
                reports.append(
                    HealthReport(component=comp.name, status="degraded", details={"error": str(exc)})
                )
        return reports
