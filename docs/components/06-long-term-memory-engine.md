# 06 — Long-Term Memory Engine

**Source:** `src/xiona/memory/{engine,db,embeddings,vector_store,summarizer}.py`
**Primary class:** `LongTermMemoryEngine(XionaComponent, BaseMemoryEngine)`
**Status:** ✅ Available

## Responsibility
Persistent, multi-tier memory across sessions with explicit user consent, vector retrieval, encryption at rest for personal data and index files, and lossless restart/reconciliation.

## Memory Tiers (`MemoryKind`)
| Kind | Purpose | Default status |
|---|---|---|
| `personal` | User preferences, identity, explicit `Remember that…` facts | Explicit command → `approved`; implicit disclosure → `pending` |
| `semantic` | Verified document chunks & no-retrain knowledge updates | `approved` only after verification |
| `episodic` | Session-scoped interaction facts | `approved` / `pending` |
| `summary` | Compacted older session turns | `approved` |
| `short_term` | Bounded recent message window + latest summary | Held in `messages` / `summaries` |

**Hard rule:** `retrieve()` **only** returns `status='approved'` rows. `pending` and `rejected` items have no FAISS vectors and are invisible to the LLM.

## Public Interface
- **Memory CRUD:** `remember(content, kind, status=None, session_id=None, language=None, metadata=None)`, `retrieve(query, k=5, kinds=None, session_id=None, min_cosine=0.06, mmr_lambda=0.75)` (cosine floor + Maximal Marginal Relevance diversification so near-duplicate chunks don't crowd out distinct facts), `get_memory(id)`, `list_memories(...)`, `set_status(id, status)`, `update_content(id, content)` (re-embeds), `forget(id)`, `rebuild_index()`, `stats()`.
- **Consent extraction:** `extract_from_user_message(text, session_id=None, language=None)` → `{is_memory_command, cleaned_query, explicit_saved, pending_candidates}` (supports `en`, `fa`, `ar`, `de` explicit prefixes incl. `که`/`أن`/`dass`, plus multilingual implicit patterns).
- **Sessions:** `create_session`, `ensure_session`, `append_message`, `get_short_term`, `list_sessions`, `get_session_messages`, `delete_session(delete_memories=True)`, `summarize_session`, `set_learning_approval`.

## Storage & Indexing
- **SQLite WAL (`db.py`):** `foreign_keys=ON`, `busy_timeout`, ACID transactions, `integrity_check()` in health reports. Content-hash deduplication per kind/scope prevents duplicate memories.
- **Embeddings (`embeddings.py`):**
  - Default: `HashedMultilingualTfidfEmbedder` (dim 4096, word unigrams/bigrams + character 3–5 grams; works across Arabic/Latin/Cyrillic/CJK scripts with L2 normalization).
  - Optional: `SentenceTransformerEmbedder` (loads a **local** `multilingual-e5` snapshot only; never downloads automatically). When absent, reports `is_semantic_neural=False` honestly.
- **Vector index (`vector_store.py`):**
  - `FaissVectorIndex`: `faiss.IndexIDMap2(faiss.IndexFlatIP(dim))` (exact inner-product over L2-normalized vectors = cosine similarity), supporting true ID-based `remove`.
  - `NumpyVectorIndex`: dependency-free exact fallback; verified to produce identical top-k rankings to FAISS.
  - `PersistentVectorStore`: encrypts the serialized index + ID map via `SecretBox` (`enc:v1:`). On startup, reconciles index size against SQLite `approved` rows and automatically rebuilds if missing or out of sync.
- **Summarization (`summarizer.py`):** `TextRankSummarizer` (similarity-graph PageRank over sentence TF-IDF) extracts key older turns deterministically without requiring a second LLM pass.

## Measured Benchmarks (reference VM)
- Embedding throughput: **1,483 texts/s**.
- FAISS exact query `k=5` (1,000 vectors): **p50 0.589 ms**, **p95 0.680 ms**.
- Full `remember()` (encrypt + SQLite commit + FAISS add + encrypted snapshot): **p50 5.60 ms**, **p95 9.61 ms**.
- Multilingual retrieval suite: **Recall@3 = 1.000**, **MRR@3 = 1.000**, **nDCG@3 = 1.000**.

## Tests
`tests/test_memory.py` (9 tests): consent filtering, ciphertext in DB/WAL/index, `0600` key, dedup/update, deletion + restart + lost-index reconciliation, FAISS/NumPy parity, compaction, and multilingual extraction.
