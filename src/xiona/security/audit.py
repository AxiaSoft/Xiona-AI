"""Append-only local audit log for security-sensitive & learning-sensitive actions."""
from __future__ import annotations

import sqlite3
import time
from typing import Any


class AuditLog:
    def __init__(self, conn_factory) -> None:
        self._conn_factory = conn_factory

    def record(self, action: str, actor: str = "user", details: dict[str, Any] | None = None) -> None:
        import json

        with self._conn_factory() as conn:
            conn.execute(
                "INSERT INTO audit_log (ts, actor, action, details_json) VALUES (?, ?, ?, ?)",
                (time.time(), actor, action, json.dumps(details or {}, ensure_ascii=False)),
            )

    def recent(self, limit: int = 100) -> list[dict[str, Any]]:
        import json

        with self._conn_factory() as conn:
            rows = conn.execute(
                "SELECT id, ts, actor, action, details_json FROM audit_log ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "actor": r["actor"],
                "action": r["action"],
                "details": json.loads(r["details_json"] or "{}"),
            }
            for r in rows
        ]
