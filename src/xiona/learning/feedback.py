"""Explicit user feedback capture -> SFT corrections and DPO preference pairs."""
from __future__ import annotations

import time
from typing import Any

from xiona.memory.db import Database, new_id
from xiona.security import AuditLog


class FeedbackCollector:
    def __init__(self, db: Database, audit: AuditLog) -> None:
        self.db = db
        self.audit = audit

    def submit(
        self,
        message_id: str,
        rating: int,
        correction: str | None = None,
        reasons: str = "",
        approve_for_learning: bool = False,
    ) -> dict[str, Any]:
        if rating not in (-1, 0, 1, 2, 3, 4, 5):
            raise ValueError("rating must be -1 (thumbs down), 1 (thumbs up), or 0..5")
        with self.db.connect() as conn:
            msg = conn.execute(
                "SELECT id, session_id, role FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
            if msg is None:
                raise KeyError(f"Message '{message_id}' not found")
            if msg["role"] != "assistant":
                raise ValueError("Feedback can only be attached to assistant messages.")
            fid = new_id()
            conn.execute(
                "INSERT INTO feedback (id, message_id, session_id, rating, correction, reasons, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (fid, message_id, msg["session_id"], rating, correction, reasons, time.time()),
            )
            if approve_for_learning:
                # Approve the full turn (preceding user message + assistant reply).
                turn = conn.execute(
                    "SELECT id FROM messages WHERE session_id = ? AND created_at <= "
                    "(SELECT created_at FROM messages WHERE id = ?) ORDER BY created_at DESC, rowid DESC LIMIT 2",
                    (msg["session_id"], message_id),
                ).fetchall()
                conn.executemany(
                    "UPDATE messages SET approved_for_learning = 1 WHERE id = ?",
                    [(r["id"],) for r in turn],
                )
        self.audit.record(
            "learning.feedback_submitted",
            details={"message_id": message_id, "rating": rating, "has_correction": bool(correction),
                     "approved": approve_for_learning},
        )
        return {"feedback_id": fid, "message_id": message_id, "approved_for_learning": approve_for_learning}

    def list_feedback(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?", (min(limit, 1000),)
            ).fetchall()
        return [dict(r) for r in rows]
