"""Persistent exact-cosine vector index: FAISS IndexIDMap2 (primary) + NumPy fallback.

Supports real deletion by external integer ID without rebuilding. Snapshots are written
atomically and optionally encrypted at rest using the local SecretBox key.
"""
from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
from typing import Protocol

import numpy as np

from xiona.security.crypto import PREFIX, SecretBox
from cryptography.fernet import Fernet

logger = logging.getLogger(__name__)


class FaissSnapshotUnavailableError(RuntimeError):
    """Existing snapshot is FAISS-encoded while faiss-cpu cannot be imported in this runtime."""


class VectorIndex(Protocol):
    dimension: int

    @property
    def size(self) -> int: ...
    def add(self, ids: list[int], vectors: np.ndarray) -> None: ...
    def remove(self, ids: list[int]) -> int: ...
    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]: ...
    def to_bytes(self) -> bytes: ...


class FaissVectorIndex:
    backend = "faiss.IndexIDMap2(IndexFlatIP)"

    def __init__(self, dimension: int, index=None) -> None:
        import faiss

        self._faiss = faiss
        self.dimension = dimension
        self.index = index if index is not None else faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))

    @property
    def size(self) -> int:
        return int(self.index.ntotal)

    def add(self, ids: list[int], vectors: np.ndarray) -> None:
        if not ids:
            return
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        id_arr = np.asarray(ids, dtype=np.int64)
        # Replace semantics: remove stale IDs before re-adding.
        self.remove(ids)
        self.index.add_with_ids(vecs, id_arr)

    def remove(self, ids: list[int]) -> int:
        if not ids or self.size == 0:
            return 0
        id_arr = np.asarray(ids, dtype=np.int64)
        return int(self.index.remove_ids(id_arr))

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self.size == 0 or k <= 0:
            return []
        q = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        k_eff = min(k, self.size)
        scores, idxs = self.index.search(q, k_eff)
        return [
            (int(i), float(s)) for i, s in zip(idxs[0], scores[0]) if int(i) != -1
        ]

    def get_vectors(self, ids: list[int]) -> np.ndarray:
        out = np.zeros((len(ids), self.dimension), dtype=np.float32)
        for row_i, int_id in enumerate(ids):
            try:
                out[row_i] = self.index.reconstruct(int(int_id))
            except RuntimeError:
                pass
        return out

    def to_bytes(self) -> bytes:
        raw = self._faiss.serialize_index(self.index)
        header = json.dumps({"dimension": self.dimension, "backend": self.backend}).encode("utf-8")
        return len(header).to_bytes(4, "little") + header + raw.tobytes()

    @classmethod
    def from_bytes(cls, blob: bytes) -> "FaissVectorIndex":
        import faiss

        hlen = int.from_bytes(blob[:4], "little")
        header = json.loads(blob[4 : 4 + hlen].decode("utf-8"))
        arr = np.frombuffer(blob[4 + hlen :], dtype=np.uint8)
        index = faiss.deserialize_index(arr)
        return cls(dimension=int(header["dimension"]), index=index)


class NumpyVectorIndex:
    """Exact cosine fallback when faiss-cpu is not installed. Same recall, O(N*d) scan."""

    backend = "numpy.exact_cosine"

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._ids = np.zeros((0,), dtype=np.int64)
        self._vecs = np.zeros((0, dimension), dtype=np.float32)

    @property
    def size(self) -> int:
        return int(len(self._ids))

    def add(self, ids: list[int], vectors: np.ndarray) -> None:
        if not ids:
            return
        self.remove(ids)
        self._ids = np.concatenate([self._ids, np.asarray(ids, dtype=np.int64)])
        self._vecs = np.vstack([self._vecs, np.asarray(vectors, dtype=np.float32)])

    def remove(self, ids: list[int]) -> int:
        if not ids or self.size == 0:
            return 0
        mask = ~np.isin(self._ids, np.asarray(ids, dtype=np.int64))
        removed = int(self.size - int(mask.sum()))
        self._ids = self._ids[mask]
        self._vecs = self._vecs[mask]
        return removed

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self.size == 0 or k <= 0:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        scores = self._vecs @ q
        k_eff = min(k, self.size)
        top = np.argpartition(-scores, k_eff - 1)[:k_eff]
        top = top[np.argsort(-scores[top])]
        return [(int(self._ids[i]), float(scores[i])) for i in top]

    def get_vectors(self, ids: list[int]) -> np.ndarray:
        out = np.zeros((len(ids), self.dimension), dtype=np.float32)
        pos = {int(v): i for i, v in enumerate(self._ids)}
        for row_i, int_id in enumerate(ids):
            if int(int_id) in pos:
                out[row_i] = self._vecs[pos[int(int_id)]]
        return out

    def to_bytes(self) -> bytes:
        buf = io.BytesIO()
        np.savez(buf, dimension=self.dimension, ids=self._ids, vecs=self._vecs)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, blob: bytes) -> "NumpyVectorIndex":
        data = np.load(io.BytesIO(blob))
        inst = cls(dimension=int(data["dimension"]))
        inst._ids = data["ids"].astype(np.int64)
        inst._vecs = data["vecs"].astype(np.float32)
        return inst


class PersistentVectorStore:
    def __init__(
        self,
        path: Path,
        dimension: int,
        key_path: Path | None = None,
        prefer_faiss: bool = True,
    ) -> None:
        self.path = path
        self.dimension = dimension
        self._fernet = Fernet(SecretBox(key_path)._load_or_create_key()) if key_path else None
        self._faiss_available = False
        self.faiss_unavailable_reason: str | None = None
        if prefer_faiss:
            try:
                import faiss  # noqa: F401

                self._faiss_available = True
            except (ImportError, OSError) as exc:
                # On Windows a missing native dependency (e.g. MSVC/OpenMP DLL) can surface
                # as OSError [WinError 126] rather than ImportError; keep exact NumPy recall.
                self.faiss_unavailable_reason = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "faiss-cpu unavailable (%s); using exact NumPy vector index.",
                    self.faiss_unavailable_reason,
                )
        self.index: VectorIndex = self._load_or_create()

    def _empty(self) -> VectorIndex:
        if self._faiss_available:
            try:
                return FaissVectorIndex(self.dimension)
            except (ImportError, OSError, RuntimeError, AttributeError) as exc:
                self._faiss_available = False
                self.faiss_unavailable_reason = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "FAISS index creation failed (%s); using exact NumPy vector index.",
                    self.faiss_unavailable_reason,
                )
        return NumpyVectorIndex(self.dimension)

    def _load_or_create(self) -> VectorIndex:
        if not self.path.is_file():
            return self._empty()
        raw = self.path.read_bytes()
        needs_resave = False
        if raw.startswith(PREFIX.encode("ascii")):
            if self._fernet is None:
                raise RuntimeError(
                    f"Vector index '{self.path}' is encrypted but no encryption key is configured."
                )
            raw = self._fernet.decrypt(raw[len(PREFIX) :])
        elif self._fernet is not None:
            # Legacy plaintext index: load then re-save encrypted below.
            needs_resave = True
        # np.savez writes a ZIP container (PK\x03\x04 / empty PK\x05\x06), not a bare .npy header;
        # FAISS snapshots start with a 4-byte little-endian JSON header length + '{'.
        if raw[:2] == b"PK" or raw[:4] == b"\x93NUM":
            idx: VectorIndex = NumpyVectorIndex.from_bytes(raw)
        elif self._faiss_available:
            try:
                idx = FaissVectorIndex.from_bytes(raw)
            except (ImportError, OSError) as exc:
                raise RuntimeError(
                    f"Could not load FAISS runtime while reading '{self.path}': {exc}"
                ) from exc
        else:
            hint = f" ({self.faiss_unavailable_reason})" if self.faiss_unavailable_reason else ""
            raise FaissSnapshotUnavailableError(
                f"Vector index '{self.path}' is FAISS-encoded but faiss-cpu failed to load{hint}. "
                "Repair faiss-cpu (on Windows, install the Microsoft Visual C++ x64 Redistributable "
                "if a DLL is missing), or remove the snapshot so it can be rebuilt from SQLite."
            )
        if needs_resave:
            self.index = idx
            self.save()
        return idx

    @property
    def backend_name(self) -> str:
        return getattr(self.index, "backend", type(self.index).__name__)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        blob = self.index.to_bytes()
        if self._fernet is not None:
            blob = PREFIX.encode("ascii") + self._fernet.encrypt(blob)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.path)

    def reset(self) -> None:
        self.index = self._empty()
        self.save()
