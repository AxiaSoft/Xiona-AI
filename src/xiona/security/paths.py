"""Filesystem sandbox: prevents path traversal and symlink escapes outside allowed roots."""
from __future__ import annotations

from pathlib import Path


class PathViolationError(PermissionError):
    pass


class PathGuard:
    def __init__(self, allowed_roots: list[Path]) -> None:
        self.allowed_roots = [r.expanduser().resolve() for r in allowed_roots]

    def add_root(self, root: Path) -> None:
        resolved = root.expanduser().resolve()
        if resolved not in self.allowed_roots:
            self.allowed_roots.append(resolved)

    def resolve(self, path: str | Path, must_exist: bool = True) -> Path:
        candidate = Path(path).expanduser()
        if must_exist:
            resolved = candidate.resolve(strict=True)
        else:
            # Resolve deepest existing parent to prevent symlink parent escapes.
            resolved = candidate.resolve(strict=False)
        for root in self.allowed_roots:
            if resolved == root or root in resolved.parents:
                return resolved
        raise PathViolationError(
            f"Access denied: '{resolved}' is outside XIONA allowed roots "
            f"({', '.join(str(r) for r in self.allowed_roots)}). "
            "Add the directory to XIONA_ALLOWED_ROOTS to permit access."
        )

    def is_allowed(self, path: str | Path) -> bool:
        try:
            self.resolve(path, must_exist=False)
            return True
        except PathViolationError:
            return False
