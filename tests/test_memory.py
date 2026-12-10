from __future__ import annotations

import builtins
import os
import stat
import sys

import numpy as np
import pytest

from xiona.contracts import MemoryKind, MemoryStatus, Role
from xiona.memory import LongTermMemoryEngine
from xiona.memory.vector_store import FaissVectorIndex, NumpyVectorIndex, PersistentVectorStore


def _block_faiss_with_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    """Simulate Windows native DLL load failure (OSError / WinError 126) on `import faiss`."""
    saved = {k: sys.modules[k] for k in list(sys.modules) if k == "faiss" or k.startswith("faiss.")}
    for k in saved:
        monkeypatch.delitem(sys.modules, k, raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "faiss" or name.startswith("faiss."):
            raise OSError(126, "The specified module could not be found")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_pending_and_rejected_memories_never_retrieved(memory):
    approved = memory.remember(
        "The deploy key rotation happens every 90 days.",
        MemoryKind.SEMANTIC,
        MemoryStatus.APPROVED,
    )
    pending = memory.remember(
        "Deploy rotation candidate pending note about 90 days schedule.",
        MemoryKind.PERSONAL,
        MemoryStatus.PENDING,
    )
    hits = memory.retrieve("deploy rotation 90 days", k=5)
    hit_ids = [h.id for h in hits]
    assert approved in hit_ids
    assert pending not in hit_ids

    # Approve -> retrievable
    assert memory.set_status(pending, MemoryStatus.APPROVED)
    assert pending in [h.id for h in memory.retrieve("deploy rotation candidate 90 days", k=5)]
    # Reject -> removed from vector index and retrieval
    assert memory.set_status(pending, MemoryStatus.REJECTED)
    assert pending not in [h.id for h in memory.retrieve("deploy rotation candidate 90 days", k=5)]


def test_personal_memory_and_index_encrypted_at_rest(memory, settings):
    secret = "My private passport note is XJ-724-Private."
    mid = memory.remember(secret, MemoryKind.PERSONAL, MemoryStatus.APPROVED)
    assert memory.get_memory(mid)["content"] == secret
    raw_db = settings.db_path.read_bytes()
    assert b"XJ-724-Private" not in raw_db
    # Check WAL too before checkpoint: plaintext must not appear there either.
    wal = settings.db_path.with_name(settings.db_path.name + "-wal")
    if wal.exists():
        assert b"XJ-724-Private" not in wal.read_bytes()
    idx_bytes = (settings.vector_dir / "memory.index").read_bytes()
    assert idx_bytes.startswith(b"enc:v1:")
    mode = stat.S_IMODE(os.stat(settings.key_path).st_mode)
    assert mode == 0o600


def test_deduplication_and_update_reembeds(memory):
    m1 = memory.remember("User lives in Nuremberg.", MemoryKind.PERSONAL, MemoryStatus.APPROVED)
    m2 = memory.remember("  user   lives in Nuremberg. ", MemoryKind.PERSONAL, MemoryStatus.APPROVED)
    assert m1 == m2
    assert memory.update_content(m1, "User relocated to Munich and works on embedded systems.")
    hits = memory.retrieve("Munich embedded systems", k=3)
    assert hits and hits[0].id == m1
    assert "Munich" in hits[0].content


def test_deletion_and_restart_persistence_and_reconcile(memory, settings):
    keep = memory.remember("SQLite uses write-ahead logging.", MemoryKind.SEMANTIC, MemoryStatus.APPROVED)
    drop = memory.remember("FAISS HNSW is a graph index.", MemoryKind.SEMANTIC, MemoryStatus.APPROVED)
    assert memory.stats()["total_vectors"] == 2
    assert memory.forget(drop)
    assert memory.stats()["total_vectors"] == 1

    restarted = LongTermMemoryEngine(settings)
    hits = restarted.retrieve("write-ahead logging SQLite", k=3)
    assert [h.id for h in hits] == [keep]

    # Simulate lost vector snapshot -> startup reconciliation rebuilds from SQLite.
    (settings.vector_dir / "memory.index").unlink()
    reconciled = LongTermMemoryEngine(settings)
    assert reconciled.stats()["total_vectors"] == 1
    assert [h.id for h in reconciled.retrieve("write-ahead logging", k=1)] == [keep]


def test_faiss_and_numpy_indexes_agree_exactly():
    rng = np.random.default_rng(7)
    vecs = rng.normal(size=(120, 64)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    q = rng.normal(size=(64,)).astype(np.float32)
    q /= np.linalg.norm(q)
    ids = list(range(10, 130))
    fi = FaissVectorIndex(64)
    ni = NumpyVectorIndex(64)
    fi.add(ids, vecs)
    ni.add(ids, vecs)
    fh = fi.search(q, k=7)
    nh = ni.search(q, k=7)
    assert [i for i, _ in fh] == [i for i, _ in nh]
    assert np.allclose([s for _, s in fh], [s for _, s in nh], atol=1e-5)
    fi.remove(ids[:20])
    ni.remove(ids[:20])
    assert fi.size == ni.size == 100
    assert [i for i, _ in fi.search(q, k=7)] == [i for i, _ in ni.search(q, k=7)]


def test_vector_store_falls_back_to_numpy_when_faiss_raises_oserror(tmp_path, monkeypatch):
    _block_faiss_with_oserror(monkeypatch)
    store = PersistentVectorStore(tmp_path / "memory.index", dimension=4)
    assert isinstance(store.index, NumpyVectorIndex)
    assert store.faiss_unavailable_reason and "OSError" in store.faiss_unavailable_reason
    vecs = np.eye(4, dtype=np.float32)
    store.index.add([1, 2, 3, 4], vecs)
    store.save()

    reloaded = PersistentVectorStore(tmp_path / "memory.index", dimension=4)
    assert isinstance(reloaded.index, NumpyVectorIndex)
    hits = reloaded.index.search(vecs[2], k=1)
    assert [i for i, _ in hits] == [3]
    assert hits[0][1] == pytest.approx(1.0)


def test_numpy_snapshot_reloads_after_faiss_becomes_available(tmp_path):
    path = tmp_path / "memory.index"
    store = PersistentVectorStore(path, dimension=4, prefer_faiss=False)
    store.index.add([1, 2], np.eye(4, dtype=np.float32)[:2])
    store.save()
    assert path.read_bytes()[:2] == b"PK"

    reloaded = PersistentVectorStore(path, dimension=4, prefer_faiss=True)
    assert isinstance(reloaded.index, NumpyVectorIndex)
    assert [i for i, _ in reloaded.index.search(np.eye(4, dtype=np.float32)[1], k=1)] == [2]


def test_existing_faiss_snapshot_without_faiss_reports_clear_error(tmp_path, monkeypatch):
    pytest.importorskip("faiss")
    path = tmp_path / "memory.index"
    store = PersistentVectorStore(path, dimension=4)
    if not isinstance(store.index, FaissVectorIndex):
        pytest.skip("real FAISS unavailable in this environment")
    store.index.add([1], np.eye(4, dtype=np.float32)[:1])
    store.save()

    _block_faiss_with_oserror(monkeypatch)
    with pytest.raises(RuntimeError, match="FAISS-encoded.*OSError"):
        PersistentVectorStore(path, dimension=4)


def test_memory_engine_recovers_faiss_snapshot_without_faiss(settings, monkeypatch):
    from dataclasses import replace

    pytest.importorskip("faiss")
    enc_settings = replace(settings, encrypt_personal_memory=True)
    first = LongTermMemoryEngine(enc_settings)
    if not isinstance(first.vectors.index, FaissVectorIndex):
        pytest.skip("real FAISS unavailable in this environment")
    mid = first.remember(
        "Q9650 workstation uses exact NumPy vector fallback.",
        MemoryKind.PERSONAL,
        MemoryStatus.APPROVED,
    )
    idx_path = enc_settings.vector_dir / "memory.index"
    assert idx_path.read_bytes().startswith(b"enc:v1:")

    _block_faiss_with_oserror(monkeypatch)
    second = LongTermMemoryEngine(enc_settings)
    assert isinstance(second.vectors.index, NumpyVectorIndex)
    assert mid in [h.id for h in second.retrieve("Q9650 workstation fallback", k=3)]
    assert idx_path.read_bytes().startswith(b"enc:v1:")
    assert list(enc_settings.vector_dir.glob("memory.index.faiss-unavailable*.bak"))
    assert b"Q9650 workstation" not in idx_path.read_bytes()


def test_model_capabilities_report_native_dll_load_error(core, monkeypatch):
    saved = {k: sys.modules[k] for k in list(sys.modules) if k == "llama_cpp" or k.startswith("llama_cpp.")}
    for k in saved:
        monkeypatch.delitem(sys.modules, k, raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "llama_cpp" or name.startswith("llama_cpp."):
            raise OSError(126, "The specified module could not be found")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    caps = {c.name: c for c in core.models.capabilities()}
    llama_cap = caps["inference.llama_cpp_gguf"]
    assert llama_cap.available is False
    assert "OSError" in llama_cap.detail and "Visual C++" in llama_cap.detail
    assert llama_cap.install_hint and "vc_redist.x64.exe" in llama_cap.install_hint


def test_model_capabilities_distinguish_illegal_instruction_from_missing_dll(core, monkeypatch):
    saved = {k: sys.modules[k] for k in list(sys.modules) if k == "llama_cpp" or k.startswith("llama_cpp.")}
    for k in saved:
        monkeypatch.delitem(sys.modules, k, raising=False)
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "llama_cpp" or name.startswith("llama_cpp."):
            exc = OSError("[WinError -1073741795] Windows Error 0xc000001d")
            exc.winerror = -1073741795  # type: ignore[attr-defined]
            raise exc
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    caps = {c.name: c for c in core.models.capabilities()}
    llama_cap = caps["inference.llama_cpp_gguf"]
    assert llama_cap.available is False
    assert "0xC000001D" in llama_cap.detail
    assert "Visual C++" not in llama_cap.detail
    assert llama_cap.install_hint and "GGML_NATIVE=OFF" in llama_cap.install_hint
    assert "GGML_SSE42=OFF" in llama_cap.install_hint


def test_sessions_short_term_memory_and_compaction(memory):
    sid = memory.create_session(language="en")
    for i in range(10):
        memory.append_message(sid, Role.USER, f"Question {i}: topic number {i} details.")
        memory.append_message(
            sid, Role.ASSISTANT, f"Answer {i}: topic number {i} uses deterministic local processing."
        )
    st = memory.get_short_term(sid, limit_messages=6)
    assert len(st["messages"]) == 6
    assert st["messages"][-1].content.startswith("Answer 9")
    res = memory.summarize_session(sid, keep_recent_messages=4)
    assert res["summarized"] is True
    assert res["summary"]
    st2 = memory.get_short_term(sid)
    assert st2["summary"] == res["summary"]
    assert memory.delete_session(sid)
    assert memory.get_short_term(sid)["messages"] == []


def test_explicit_remember_vs_implicit_candidate(memory):
    explicit = memory.extract_from_user_message("Remember that I drink black coffee.", language="en")
    assert explicit["is_memory_command"] is True
    assert len(explicit["explicit_saved"]) == 1
    saved = memory.get_memory(explicit["explicit_saved"][0])
    assert saved["status"] == "approved"
    assert saved["content"] == "I drink black coffee."

    implicit = memory.extract_from_user_message("By the way, I prefer dark mode in editors.", language="en")
    assert implicit["is_memory_command"] is False
    assert len(implicit["pending_candidates"]) == 1
    cand = memory.get_memory(implicit["pending_candidates"][0])
    assert cand["status"] == "pending"


def test_persian_arabic_german_explicit_and_implicit_extraction(memory):
    fa = memory.extract_from_user_message("یادت باشه که شهر محل زندگی من نورنبرگ است.", language="fa")
    assert fa["is_memory_command"] is True
    fa_mem = memory.get_memory(fa["explicit_saved"][0])
    assert fa_mem["content"] == "شهر محل زندگی من نورنبرگ است."
    assert fa_mem["status"] == "approved"

    ar = memory.extract_from_user_message("احفظ أن القهوة المفضلة لدي هي الإسبريسو.", language="ar")
    assert ar["is_memory_command"] is True
    ar_mem = memory.get_memory(ar["explicit_saved"][0])
    assert ar_mem["content"] == "القهوة المفضلة لدي هي الإسبريسو."
    # Must NOT strip أنني (first-person verb prefix) when not followed by whitespace.
    ar2 = memory.extract_from_user_message("احفظ أنني أعمل مهندساً.", language="ar")
    assert memory.get_memory(ar2["explicit_saved"][0])["content"] == "أنني أعمل مهندساً."

    de = memory.extract_from_user_message("Merke dir, dass ich dunkle Themes bevorzuge.", language="de")
    assert de["is_memory_command"] is True
    assert memory.get_memory(de["explicit_saved"][0])["content"] == "ich dunkle Themes bevorzuge."

    fa_imp = memory.extract_from_user_message("شهر محل زندگی من نورنبرگ است.", language="fa")
    assert fa_imp["is_memory_command"] is False
    assert len(fa_imp["pending_candidates"]) == 1


def test_empty_and_oversized_memory_rejected(memory):
    with pytest.raises(ValueError):
        memory.remember("   ", MemoryKind.PERSONAL)
    with pytest.raises(ValueError):
        memory.remember("x" * 5000, MemoryKind.PERSONAL)
