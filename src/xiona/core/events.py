"""Lightweight async pub/sub event bus decoupling all XIONA engines."""
from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("xiona.events")

Handler = Callable[["Event"], Awaitable[None] | None]


@dataclass(slots=True)
class Event:
    topic: str
    payload: dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    source: str = "core"


class EventBus:
    """Topic-based pub/sub supporting exact topics and 'prefix.*' wildcards."""

    def __init__(self) -> None:
        self._subscribers: dict[str, list[Handler]] = defaultdict(list)
        self._history: list[Event] = []
        self._max_history = 256
        self._lock = asyncio.Lock()

    def subscribe(self, topic_pattern: str, handler: Handler) -> Callable[[], None]:
        self._subscribers[topic_pattern].append(handler)

        def unsubscribe() -> None:
            if handler in self._subscribers.get(topic_pattern, []):
                self._subscribers[topic_pattern].remove(handler)

        return unsubscribe

    def _matching(self, topic: str) -> list[Handler]:
        handlers: list[Handler] = []
        for pattern, fns in self._subscribers.items():
            if pattern == "*" or pattern == topic:
                handlers.extend(fns)
            elif pattern.endswith(".*") and topic.startswith(pattern[:-2] + "."):
                handlers.extend(fns)
        return handlers

    async def publish(self, topic: str, payload: dict[str, Any], source: str = "core") -> Event:
        event = Event(topic=topic, payload=payload, source=source)
        async with self._lock:
            self._history.append(event)
            if len(self._history) > self._max_history:
                self._history = self._history[-self._max_history :]
        for handler in self._matching(topic):
            try:
                result = handler(event)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                logger.exception("Event handler failed for topic %s", topic)
        return event

    def recent(self, limit: int = 50, prefix: str | None = None) -> list[Event]:
        items = self._history
        if prefix:
            items = [e for e in items if e.topic.startswith(prefix)]
        return list(items[-limit:])
