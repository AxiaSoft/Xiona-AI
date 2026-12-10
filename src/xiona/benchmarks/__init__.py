"""XIONA benchmark package (lazy exports so `python -m xiona.benchmarks.runner` is clean)."""
from __future__ import annotations

from typing import Any

__all__ = ["run_all", "to_markdown"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import runner

        return getattr(runner, name)
    raise AttributeError(name)
