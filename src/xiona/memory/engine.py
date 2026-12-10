"""Persistent Memory Engine: short-term, episodic, semantic, summary & user-approved personal memory.

Guarantees:
- Survives process restarts (SQLite WAL + atomic vector snapshot).
- Personal memories are encrypted at rest (AES-128-CBC + HMAC-SHA256) when enabled.
- Unapproved ('pending') or rejected memories are NEVER injected into model prompts.
- Explicit deletion removes both the DB row and the FAISS/NumPy vector.
- Index/DB consistency is reconciled on startup.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from collections import Counter
from typing import Any, Callable

logger = logging.getLogger(__name__)

from xiona.contracts import (
    BaseEmbedder,
    BaseMemoryEngine,
    CapabilityStatus,
    ChatMessage,
    HealthReport,
    MemoryKind,
    MemoryStatus,
    RetrievedMemory,
    Role,
    XionaComponent,
)
from xiona.core.config import XionaSettings
from xiona.security import AuditLog, SecretBox
from .db import Database, new_id
from .embeddings import (
    HashedMultilingualTfidfEmbedder,
    SentenceTransformerEmbedder,
    find_local_sentence_transformer,
)
from .summarizer import TextRankSummarizer
from .vector_store import (
    FaissSnapshotUnavailableError,
    NumpyVectorIndex,
    PersistentVectorStore,
)

_KIND_PRIORITY = {
    MemoryKind.PERSONAL: 1.0,
    MemoryKind.SEMANTIC: 0.9,
    MemoryKind.SUMMARY: 0.7,
    MemoryKind.EPISODIC: 0.6,
}

# Explicit "remember ..." commands = direct user instruction -> auto-approved.
_EXPLICIT_REMEMBER_RE = re.compile(
    r"^\s*(?:remember(?:\s+that)?|note(?:\s+that)?|keep in mind(?:\s+that)?|save(?:\s+that)?)\s*[:,:-]?\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_FA_REMEMBER_RE = re.compile(
    r"^\s*(?:یادت\s+(?:باشه|بماند)|به\s+یاد\s+بسپار|یادداشت\s+کن)\s*[:,،:-]?\s*(?:(?:که|اینکه)\s+)?(.+)$",
    re.DOTALL,
)
_AR_REMEMBER_RE = re.compile(
    r"^\s*(?:تذكر|احفظ|تذکّر)\s*[:,،:-]?\s*(?:(?:أن|ان|أنّ)\s+)?(.+)$", re.DOTALL
)
_DE_REMEMBER_RE = re.compile(r"^\s*(?:merke\s+dir|merk\s+dir|behalte)(?:\s*,?\s*dass)?\s*[:,:-]?\s*(.+)$", re.IGNORECASE | re.DOTALL)

# Implicit self-disclosures become *pending* personal candidates requiring user approval.
_PERSONAL_PATTERNS = [
    re.compile(r"\b(?:my name is|i am called|call me)\s+([\w\- ]{2,50})", re.I),
    re.compile(r"\b(?:i prefer|i like|i dislike|i hate|i work as|i live in|my favorite)\b[^.!?\n]{2,120}", re.I),
    re.compile(r"\b(?:ich heiße|ich bevorzuge|ich arbeite als|ich wohne in|ich mag)\b[^.!?\n]{2,120}", re.I),
    re.compile(
        r"(?:اسم من|من ترجیح می[‌ ]دهم|من دوست دارم|من در [^.!?\n]{1,40} زندگی می[‌ ]کنم|شهر محل زندگی من)[^.!?\n]{0,100}"
    ),
    re.compile(r"(?:اسمي|أنا أفضل|أفضل|أعمل كـ|أعيش في)[^.!?\n]{0,100}"),
    re.compile(r"(?:je m'appelle|je préfère|j'aime|je travaille comme)[^.!?\n]{2,120}", re.I),
    re.compile(r"(?:me llamo|prefiero|trabajo como|vivo en)\b[^.!?\n]{2,120}", re.I),
]


class LongTermMemoryEngine(XionaComponent, BaseMemoryEngine):
    name = "memory"

    def __init__(
        self,
        settings: XionaSettings,
        embedder: BaseEmbedder | None = None,
        batch_size: int = 16,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.db = Database(settings.db_path)
        self.audit = AuditLog(self.db.connect)
        self.secret_box = SecretBox(settings.key_path) if settings.encrypt_personal_memory else None
        self._lock = threading.RLock()
        self.embedder: BaseEmbedder = embedder or self._select_embedder(batch_size)
        self.summarizer = TextRankSummarizer(self.embedder)
        index_path = settings.vector_dir / "memory.index"
        key_path = settings.key_path if settings.encrypt_personal_memory else None
        try:
            self.vectors = PersistentVectorStore(
                path=index_path,
                dimension=self.embedder.dimension,
                key_path=key_path,
            )
        except FaissSnapshotUnavailableError as exc:
            # e.g. faiss-cpu was removed after an unsupported-CPU preflight. SQLite is the
            # source of truth: keep the old snapshot as a backup, start an encrypted exact
            # NumPy index, and let _reconcile_index()/rebuild_index() repopulate from SQLite.
            logger.warning("%s Rebuilding with exact NumPy index from SQLite.", exc)
            if index_path.is_file():
                index_path.parent.mkdir(parents=True, exist_ok=True)
                backup = index_path.with_name(index_path.name + ".faiss-unavailable.bak")
                if backup.exists():
                    backup = index_path.with_name(
                        f"{index_path.name}.faiss-unavailable.{int(time.time())}.bak"
                    )
                os.replace(index_path, backup)
            self.vectors = PersistentVectorStore(
                path=index_path,
                dimension=self.embedder.dimension,
                key_path=key_path,
                prefer_faiss=False,
            )
            assert isinstance(self.vectors.index, NumpyVectorIndex)
            if self.vectors.index.size == 0:
                # Force rebuild even when vector_map row count happens to match zero-size state.
                self.rebuild_index()
        self._reconcile_index()

    def _select_embedder(self, batch_size: int) -> BaseEmbedder:
        saved_kind = self.db.get_setting("memory.embedder_kind")
        if saved_kind == "sentence_transformers":
            found = find_local_sentence_transformer(self.settings.models_dir)
            if found is not None:
                try:
                    emb = SentenceTransformerEmbedder(found[0], found[1], batch_size)
                    self.db.set_setting("memory.embedder_dim", emb.dimension)
                    return emb
                except Exception:
                    pass
        if saved_kind in (None, "tfidf") and self.settings.embedder_backend in ("auto", "sentence_transformers"):
            found = find_local_sentence_transformer(self.settings.models_dir)
            if found is not None and saved_kind is None:
                try:
                    emb = SentenceTransformerEmbedder(found[0], found[1], batch_size)
                    self.db.set_setting("memory.embedder_kind", "sentence_transformers")
                    self.db.set_setting("memory.embedder_dim", emb.dimension)
                    return emb
                except Exception:
                    pass
        state = self.db.get_setting("memory.tfidf_state")
        emb = HashedMultilingualTfidfEmbedder.from_state(state) if state else HashedMultilingualTfidfEmbedder()
        self.db.set_setting("memory.embedder_kind", "tfidf")
        self.db.set_setting("memory.embedder_dim", emb.dimension)
        return emb

    def _persist_embedder_state(self) -> None:
        if isinstance(self.embedder, HashedMultilingualTfidfEmbedder):
            self.db.set_setting("memory.tfidf_state", self.embedder.to_state())

    def _encode_for_storage(self, content: str, kind: MemoryKind) -> tuple[str, int]:
        if kind == MemoryKind.PERSONAL and self.secret_box is not None:
            return self.secret_box.encrypt(content), 1
        return content, 0

    def _decode_content(self, stored: str) -> str:
        if self.secret_box is not None and SecretBox.is_encrypted(stored):
            return self.secret_box.decrypt(stored)
        return stored

    @staticmethod
    def _hash_content(content: str) -> str:
        norm = " ".join(content.lower().split())
        return hashlib.sha256(norm.encode("utf-8")).hexdigest()

    def _reconcile_index(self) -> None:
        """Ensure every non-rejected memory has a vector after crashes or manual DB edits."""
        with self._lock, self.db.read() as conn:
            total_active = conn.execute(
                "SELECT COUNT(*) AS c FROM memories WHERE status != 'rejected'"
            ).fetchone()["c"]
            mapped = conn.execute("SELECT COUNT(*) AS c FROM vector_map").fetchone()["c"]
        if (
            total_active != mapped
            or self.vectors.index.size != mapped
            or self.vectors.index.dimension != self.embedder.dimension
        ):
            self.rebuild_index()

    def rebuild_index(self) -> int:
        """Re-embed all non-rejected memories (used for recovery and embedder migration)."""
        with self._lock:
            with self.db.connect() as conn:
                conn.execute("DELETE FROM vector_map")
                rows = conn.execute(
                    "SELECT id, kind, content FROM memories WHERE status != 'rejected' ORDER BY created_at"
                ).fetchall()
                int_ids: list[int] = []
                texts: list[str] = []
                for r in rows:
                    cur = conn.execute("INSERT INTO vector_map (memory_id) VALUES (?)", (r["id"],))
                    int_ids.append(int(cur.lastrowid))
                    texts.append(self._decode_content(r["content"]))
            self.vectors.reset()
            if texts:
                if isinstance(self.embedder, HashedMultilingualTfidfEmbedder):
                    self.embedder.df = {}
                    self.embedder.n_docs = 0
                    self.embedder.observe_documents(texts)
                    self._persist_embedder_state()
                vecs = self.embedder.embed(texts)
                self.vectors.index.add(int_ids, vecs)
                self.vectors.save()
            self.audit.record("memory.index_rebuilt", details={"count": len(texts)})
            return len(texts)

    # ------------------------------------------------------------------ Memories
    def remember(
        self,
        content: str,
        kind: MemoryKind,
        status: MemoryStatus | None = None,
        session_id: str | None = None,
        language: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        content = content.strip()
        if not content:
            raise ValueError("Cannot store empty memory.")
        if kind == MemoryKind.PERSONAL and len(content) > 4000:
            raise ValueError("Personal memory exceeds 4000 characters.")
        if len(content) > 64_000:
            raise ValueError("Memory exceeds 64,000 characters.")
        if status is None:
            status = MemoryStatus.PENDING if kind in (MemoryKind.PERSONAL, MemoryKind.SEMANTIC) else MemoryStatus.APPROVED

        content_hash = self._hash_content(content)
        now = time.time()
        with self._lock:
            with self.db.connect() as conn:
                existing = conn.execute(
                    "SELECT id, status FROM memories WHERE content_hash = ? AND kind = ? AND status != 'rejected'",
                    (content_hash, kind.value),
                ).fetchone()
                if existing:
                    # Upgrade pending -> approved if explicitly approved now.
                    if status == MemoryStatus.APPROVED and existing["status"] != MemoryStatus.APPROVED.value:
                        conn.execute(
                            "UPDATE memories SET status = 'approved', updated_at = ? WHERE id = ?",
                            (now, existing["id"]),
                        )
                    return str(existing["id"])

                mem_id = new_id()
                stored, encrypted = self._encode_for_storage(content, kind)
                conn.execute(
                    "INSERT INTO memories (id, kind, status, content, language, session_id, "
                    "created_at, updated_at, encrypted, content_hash, metadata_json) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        mem_id, kind.value, status.value, stored, language, session_id,
                        now, now, encrypted, content_hash,
                        json.dumps(metadata or {}, ensure_ascii=False),
                    ),
                )
                int_id: int | None = None
                if status != MemoryStatus.REJECTED:
                    cur = conn.execute("INSERT INTO vector_map (memory_id) VALUES (?)", (mem_id,))
                    int_id = int(cur.lastrowid)

            if int_id is not None:
                if isinstance(self.embedder, HashedMultilingualTfidfEmbedder):
                    self.embedder.observe_documents([content])
                    self._persist_embedder_state()
                vec = self.embedder.embed([content])
                self.vectors.index.add([int_id], vec)
                self.vectors.save()
            self.audit.record(
                "memory.created",
                details={"id": mem_id, "kind": kind.value, "status": status.value},
            )
            return mem_id

    def retrieve(
        self,
        query: str,
        k: int = 5,
        kinds: list[MemoryKind] | None = None,
        session_id: str | None = None,
        min_cosine: float = 0.06,
        mmr_lambda: float = 0.75,
    ) -> list[RetrievedMemory]:
        """Hybrid retrieval: exact cosine + recency + kind prior, diversified with MMR.

        Only APPROVED memories are eligible.
        """
        if not query.strip() or k <= 0:
            return []
        with self._lock:
            if self.vectors.index.size == 0:
                return []
            if isinstance(self.embedder, SentenceTransformerEmbedder):
                qvec = self.embedder.embed_query(query)[0]
            else:
                qvec = self.embedder.embed([query])[0]
            candidates = self.vectors.index.search(qvec, k=min(max(k * 6, 24), self.vectors.index.size))
            if not candidates:
                return []
            int_ids = [cid for cid, _ in candidates]
            placeholders = ",".join("?" for _ in int_ids)
            sql = (
                f"SELECT m.*, vm.int_id FROM vector_map vm JOIN memories m ON m.id = vm.memory_id "
                f"WHERE vm.int_id IN ({placeholders}) AND m.status = 'approved'"
            )
            params: list[Any] = list(int_ids)
            if kinds:
                sql += f" AND m.kind IN ({','.join('?' for _ in kinds)})"
                params.extend(kd.value for kd in kinds)
            if session_id is not None:
                sql += " AND (m.session_id = ? OR m.session_id IS NULL)"
                params.append(session_id)
            with self.db.read() as conn:
                rows = {int(r["int_id"]): r for r in conn.execute(sql, params).fetchall()}

            scored: list[tuple[int, float, float, Any]] = []
            now = time.time()
            for cid, cos in candidates:
                row = rows.get(cid)
                if row is None or cos < min_cosine:
                    continue
                kind = MemoryKind(row["kind"])
                age_days = max(0.0, (now - float(row["created_at"])) / 86400.0)
                recency = math.exp(-age_days / 30.0)  # 30-day half-life-ish decay
                hybrid = 0.82 * max(0.0, cos) + 0.10 * recency + 0.08 * _KIND_PRIORITY[kind]
                scored.append((cid, cos, hybrid, row))
            if not scored:
                return []

            cand_vecs = self.vectors.index.get_vectors([s[0] for s in scored])
            selected: list[int] = []
            remaining = list(range(len(scored)))
            while remaining and len(selected) < k:
                best_idx = max(
                    remaining,
                    key=lambda i: mmr_lambda * scored[i][2]
                    - (1 - mmr_lambda)
                    * max((float(max(0.0, cand_vecs[i] @ cand_vecs[j])) for j in selected), default=0.0),
                )
                selected.append(best_idx)
                remaining.remove(best_idx)

            results: list[RetrievedMemory] = []
            for i in selected:
                _, cos, hybrid, row = scored[i]
                results.append(
                    RetrievedMemory(
                        id=row["id"],
                        kind=MemoryKind(row["kind"]),
                        content=self._decode_content(row["content"]),
                        score=round(hybrid, 4),
                        language=row["language"],
                        session_id=row["session_id"],
                        created_at=row["created_at"],
                        metadata={
                            **json.loads(row["metadata_json"] or "{}"),
                            "cosine": round(cos, 4),
                        },
                    )
                )
            return results

    def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        with self.db.read() as conn:
            r = conn.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if r is None:
            return None
        d = dict(r)
        d["content"] = self._decode_content(d["content"])
        d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
        return d

    def list_memories(
        self,
        kind: MemoryKind | None = None,
        status: MemoryStatus | None = None,
        session_id: str | None = None,
        query: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        sql = "SELECT * FROM memories WHERE 1=1"
        params: list[Any] = []
        if kind:
            sql += " AND kind = ?"
            params.append(kind.value)
        if status:
            sql += " AND status = ?"
            params.append(status.value)
        if session_id:
            sql += " AND session_id = ?"
            params.append(session_id)
        sql += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([min(limit, 1000), max(offset, 0)])
        with self.db.read() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["content"] = self._decode_content(d["content"])
            d["metadata"] = json.loads(d.pop("metadata_json") or "{}")
            if query and query.lower() not in d["content"].lower():
                continue
            out.append(d)
        return out

    def set_status(self, memory_id: str, status: MemoryStatus) -> bool:
        with self._lock:
            with self.db.connect() as conn:
                row = conn.execute(
                    "SELECT m.kind, m.content, vm.int_id FROM memories m "
                    "LEFT JOIN vector_map vm ON vm.memory_id = m.id WHERE m.id = ?",
                    (memory_id,),
                ).fetchone()
                if row is None:
                    return False
                conn.execute(
                    "UPDATE memories SET status = ?, updated_at = ? WHERE id = ?",
                    (status.value, time.time(), memory_id),
                )
                int_id = row["int_id"]
                if status == MemoryStatus.REJECTED:
                    if int_id is not None:
                        conn.execute("DELETE FROM vector_map WHERE memory_id = ?", (memory_id,))
                elif int_id is None:
                    cur = conn.execute("INSERT INTO vector_map (memory_id) VALUES (?)", (memory_id,))
                    int_id = int(cur.lastrowid)
                    plaintext = self._decode_content(row["content"])
                    if isinstance(self.embedder, HashedMultilingualTfidfEmbedder):
                        self.embedder.observe_documents([plaintext])
                        self._persist_embedder_state()
                    vec = self.embedder.embed([plaintext])
                    self.vectors.index.add([int_id], vec)
                if status == MemoryStatus.REJECTED and row["int_id"] is not None:
                    self.vectors.index.remove([int(row["int_id"])])
                self.vectors.save()
            self.audit.record("memory.status_changed", details={"id": memory_id, "status": status.value})
            return True

    def update_content(self, memory_id: str, new_content: str) -> bool:
        new_content = new_content.strip()
        if not new_content:
            raise ValueError("Memory content cannot be empty.")
        with self._lock:
            with self.db.connect() as conn:
                row = conn.execute(
                    "SELECT m.kind, m.status, vm.int_id FROM memories m "
                    "LEFT JOIN vector_map vm ON vm.memory_id = m.id WHERE m.id = ?",
                    (memory_id,),
                ).fetchone()
                if row is None:
                    return False
                kind = MemoryKind(row["kind"])
                stored, encrypted = self._encode_for_storage(new_content, kind)
                conn.execute(
                    "UPDATE memories SET content = ?, encrypted = ?, content_hash = ?, updated_at = ? WHERE id = ?",
                    (stored, encrypted, self._hash_content(new_content), time.time(), memory_id),
                )
                int_id = row["int_id"]
                if int_id is None and row["status"] != MemoryStatus.REJECTED.value:
                    cur = conn.execute("INSERT INTO vector_map (memory_id) VALUES (?)", (memory_id,))
                    int_id = int(cur.lastrowid)
            if int_id is not None:
                if isinstance(self.embedder, HashedMultilingualTfidfEmbedder):
                    self.embedder.observe_documents([new_content])
                    self._persist_embedder_state()
                vec = self.embedder.embed([new_content])
                self.vectors.index.add([int(int_id)], vec)
                self.vectors.save()
            self.audit.record("memory.updated", details={"id": memory_id})
            return True

    def forget(self, memory_id: str) -> bool:
        with self._lock:
            with self.db.connect() as conn:
                row = conn.execute(
                    "SELECT int_id FROM vector_map WHERE memory_id = ?", (memory_id,)
                ).fetchone()
                cur = conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
                deleted = cur.rowcount > 0
            if deleted and row is not None:
                self.vectors.index.remove([int(row["int_id"])])
                self.vectors.save()
            if deleted:
                self.audit.record("memory.deleted", details={"id": memory_id})
            return deleted

    def extract_from_user_message(
        self, text: str, session_id: str | None = None, language: str | None = None
    ) -> dict[str, Any]:
        """Extract explicit 'remember ...' commands (approved) and personal candidates (pending)."""
        stripped = text.strip()
        explicit_fact: str | None = None
        cleaned_query = stripped
        for rx in (_EXPLICIT_REMEMBER_RE, _FA_REMEMBER_RE, _AR_REMEMBER_RE, _DE_REMEMBER_RE):
            m = rx.match(stripped)
            if m:
                explicit_fact = m.group(1).strip()
                cleaned_query = ""
                break
        approved_ids: list[str] = []
        pending_ids: list[str] = []
        if explicit_fact:
            mid = self.remember(
                explicit_fact, MemoryKind.PERSONAL, MemoryStatus.APPROVED, session_id, language,
                metadata={"source": "explicit_remember_command"},
            )
            approved_ids.append(mid)
        else:
            for rx in _PERSONAL_PATTERNS:
                m = rx.search(stripped)
                if m:
                    fact = m.group(0).strip()
                    if 4 <= len(fact) <= 200:
                        mid = self.remember(
                            fact, MemoryKind.PERSONAL, MemoryStatus.PENDING, session_id, language,
                            metadata={"source": "auto_candidate"},
                        )
                        pending_ids.append(mid)
                    break
        return {
            "cleaned_query": cleaned_query,
            "explicit_saved": approved_ids,
            "pending_candidates": pending_ids,
            "is_memory_command": explicit_fact is not None,
        }

    # ------------------------------------------------------- Sessions & short-term memory
    def create_session(
        self, title: str = "", language: str | None = None, metadata: dict[str, Any] | None = None
    ) -> str:
        sid = new_id()
        now = time.time()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO sessions (id, title, created_at, updated_at, language, metadata_json) "
                "VALUES (?,?,?,?,?,?)",
                (sid, title, now, now, language, json.dumps(metadata or {}, ensure_ascii=False)),
            )
        return sid

    def ensure_session(self, session_id: str | None, title: str = "", language: str | None = None) -> str:
        if session_id:
            with self.db.read() as conn:
                if conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone():
                    return session_id
        return self.create_session(title=title, language=language)

    def append_message(
        self,
        session_id: str,
        role: Role | str,
        content: str,
        language: str | None = None,
        token_count: int = 0,
        model_id: str | None = None,
        usage: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        approved_for_learning: bool = False,
    ) -> str:
        mid = new_id()
        now = time.time()
        role_val = role.value if isinstance(role, Role) else role
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO messages (id, session_id, role, content, language, created_at, "
                "token_count, model_id, usage_json, approved_for_learning, metadata_json) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    mid, session_id, role_val, content, language, now, token_count, model_id,
                    json.dumps(usage or {}), 1 if approved_for_learning else 0,
                    json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )
            title_update = ""
            if role_val == "user":
                row = conn.execute("SELECT title FROM sessions WHERE id = ?", (session_id,)).fetchone()
                if row and not row["title"]:
                    title_update = content.strip().replace("\n", " ")[:80]
            if title_update:
                conn.execute(
                    "UPDATE sessions SET updated_at = ?, title = ?, language = COALESCE(language, ?) WHERE id = ?",
                    (now, title_update, language, session_id),
                )
            else:
                conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        return mid

    def get_short_term(self, session_id: str, limit_messages: int | None = None) -> dict[str, Any]:
        limit = limit_messages or (self.settings.short_term_turns * 2)
        with self.db.read() as conn:
            sess = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            rows = conn.execute(
                "SELECT * FROM (SELECT * FROM messages WHERE session_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?) "
                "ORDER BY created_at ASC, rowid ASC",
                (session_id, limit),
            ).fetchall()
            total = conn.execute(
                "SELECT COUNT(*) AS c FROM messages WHERE session_id = ?", (session_id,)
            ).fetchone()["c"]
        messages = [
            ChatMessage(
                role=Role(r["role"]),
                content=r["content"],
                language=r["language"],
                metadata={"id": r["id"], "created_at": r["created_at"]},
            )
            for r in rows
        ]
        return {
            "session_id": session_id,
            "summary": sess["summary"] if sess else "",
            "messages": messages,
            "total_messages": int(total),
            "compacted": int(total) > len(rows),
        }

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count "
                "FROM sessions s ORDER BY updated_at DESC LIMIT ?",
                (min(limit, 500),),
            ).fetchall()
        return [
            {
                "id": r["id"], "title": r["title"], "created_at": r["created_at"],
                "updated_at": r["updated_at"], "language": r["language"],
                "summary": r["summary"], "message_count": r["message_count"],
            }
            for r in rows
        ]

    def get_session_messages(self, session_id: str, limit: int = 500) -> list[dict[str, Any]]:
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY created_at ASC, rowid ASC LIMIT ?",
                (session_id, min(limit, 5000)),
            ).fetchall()
        return [
            {
                **dict(r),
                "usage": json.loads(r["usage_json"] or "{}"),
                "metadata": json.loads(r["metadata_json"] or "{}"),
            }
            for r in rows
        ]

    def delete_session(self, session_id: str, delete_memories: bool = True) -> bool:
        with self._lock:
            with self.db.connect() as conn:
                int_ids: list[int] = []
                if delete_memories:
                    rows = conn.execute(
                        "SELECT vm.int_id FROM vector_map vm JOIN memories m ON m.id = vm.memory_id "
                        "WHERE m.session_id = ?",
                        (session_id,),
                    ).fetchall()
                    int_ids = [int(r["int_id"]) for r in rows]
                    conn.execute("DELETE FROM memories WHERE session_id = ?", (session_id,))
                cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
                deleted = cur.rowcount > 0
            if int_ids:
                self.vectors.index.remove(int_ids)
                self.vectors.save()
            if deleted:
                self.audit.record("session.deleted", details={"session_id": session_id})
            return deleted

    def summarize_session(
        self,
        session_id: str,
        keep_recent_messages: int | None = None,
        llm_summarize: Callable[[str], str] | None = None,
    ) -> dict[str, Any]:
        """Compact older turns into a persistent session summary + episodic memory."""
        keep = keep_recent_messages or max(4, self.settings.short_term_turns)
        with self.db.read() as conn:
            sess = conn.execute("SELECT summary, language FROM sessions WHERE id = ?", (session_id,)).fetchone()
            rows = conn.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY created_at ASC, rowid ASC",
                (session_id,),
            ).fetchall()
        if sess is None:
            raise KeyError(f"Session '{session_id}' not found")
        if len(rows) <= keep:
            return {"session_id": session_id, "summarized": False, "reason": "below_compaction_threshold"}

        older = rows[:-keep]
        transcript = "\n".join(f"{r['role'].upper()}: {r['content']}" for r in older)
        prior = sess["summary"]
        combined = f"{prior}\n{transcript}".strip() if prior else transcript
        if llm_summarize is not None:
            summary = llm_summarize(combined).strip()
            method = "llm_abstractive"
        else:
            res = self.summarizer.summarize(combined, max_sentences=6, max_chars=1500)
            summary, method = res["summary"], res["method"]
        with self.db.connect() as conn:
            conn.execute("UPDATE sessions SET summary = ? WHERE id = ?", (summary, session_id))
        mem_id = self.remember(
            summary,
            MemoryKind.SUMMARY,
            MemoryStatus.APPROVED,
            session_id=session_id,
            language=sess["language"],
            metadata={"method": method, "source_message_count": len(older)},
        )
        return {
            "session_id": session_id,
            "summarized": True,
            "method": method,
            "summary": summary,
            "memory_id": mem_id,
            "messages_compacted": len(older),
        }

    def set_learning_approval(self, message_ids: list[str], approved: bool) -> int:
        if not message_ids:
            return 0
        with self.db.connect() as conn:
            cur = conn.executemany(
                "UPDATE messages SET approved_for_learning = ? WHERE id = ?",
                [(1 if approved else 0, mid) for mid in message_ids],
            )
        self.audit.record(
            "learning.approval_changed",
            details={"count": len(message_ids), "approved": approved},
        )
        return len(message_ids)

    def stats(self) -> dict[str, Any]:
        with self.db.read() as conn:
            by_kind = {
                f"{r['kind']}:{r['status']}": r["c"]
                for r in conn.execute(
                    "SELECT kind, status, COUNT(*) AS c FROM memories GROUP BY kind, status"
                ).fetchall()
            }
            sessions = conn.execute("SELECT COUNT(*) AS c FROM sessions").fetchone()["c"]
            messages = conn.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]
            approved_msgs = conn.execute(
                "SELECT COUNT(*) AS c FROM messages WHERE approved_for_learning = 1"
            ).fetchone()["c"]
        return {
            "memories": by_kind,
            "total_vectors": self.vectors.index.size,
            "sessions": int(sessions),
            "messages": int(messages),
            "approved_for_learning_messages": int(approved_msgs),
            "embedder": self.embedder.model_name,
            "semantic_neural_embedder": self.embedder.is_semantic_neural,
            "embedding_dim": self.embedder.dimension,
            "vector_backend": self.vectors.backend_name,
            "encrypted_at_rest": self.secret_box is not None,
            "sqlite_integrity": self.db.integrity_check(),
        }

    def capabilities(self) -> list[CapabilityStatus]:
        return [
            CapabilityStatus(
                name="memory.persistent_sqlite",
                available=True,
                backend="sqlite3-wal",
                detail=f"DB at {self.db.path}",
            ),
            CapabilityStatus(
                name="memory.vector_search",
                available=True,
                backend=self.vectors.backend_name,
                detail=f"Exact cosine search with native deletion; dim={self.embedder.dimension}",
            ),
            CapabilityStatus(
                name="memory.neural_semantic_embeddings",
                available=self.embedder.is_semantic_neural,
                backend=self.embedder.model_name,
                detail=(
                    "Neural multilingual sentence embeddings active."
                    if self.embedder.is_semantic_neural
                    else "Using honest lexical TF-IDF (word+char n-grams). Install a local "
                    "multilingual-e5-small snapshot for paraphrase-level semantic recall."
                ),
                requires_download=not self.embedder.is_semantic_neural,
            ),
            CapabilityStatus(
                name="memory.encrypted_personal_store",
                available=self.secret_box is not None,
                backend="fernet-aes128-hmac" if self.secret_box else None,
                detail="Personal memories and vector index encrypted at rest."
                if self.secret_box
                else "Encryption disabled via XIONA_ENCRYPT_PERSONAL_MEMORY=false.",
            ),
        ]

    def health(self) -> HealthReport:
        st = self.stats()
        return HealthReport(
            component=self.name,
            status="ok" if st["sqlite_integrity"] == "ok" else "degraded",
            details=st,
        )
