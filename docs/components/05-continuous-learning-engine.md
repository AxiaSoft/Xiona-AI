# 05 — Continuous Learning Engine

**Source:** `src/xiona/learning/{engine,datasets,feedback,knowledge,evals}.py`
**Primary class:** `ContinuousLearningEngine(XionaComponent)`
**Status:** ✅ Available (GGUF direct weight fine-tuning explicitly unsupported)

## Responsibility
Real, measurable, consent-gated learning: collecting approved data, building reproducible datasets, updating knowledge immediately without retraining, running background training jobs with promotion gates, and evaluating each subsystem objectively.

## Submodules & Interfaces

### 1. Feedback (`FeedbackCollector`)
`submit(message_id, rating: -1|0|1, correction: str | None, approve_for_learning: bool)`
- 👍 (`rating=1`) marks the turn approved for SFT.
- 👎 (`rating=-1`) + `correction` stores both an approved corrected SFT sample and a **DPO preference pair** (`prompt`, `chosen=correction`, `rejected=original_answer`).

### 2. Document Ingestion (`DocumentIngestor` + `knowledge.py`)
- Formats: `.pdf` (`pypdf`), `.md`, `.txt`, `.html` (strips `<script>`/`<style>`), `.csv`, `.json`.
- `ingest(path_or_bytes, verified=False)`: content-hash deduplication, sentence-aware overlapping chunking, writes chunks to memory as **`pending`** by default.
- `verify_document(id, True)`: promotes all chunks to `approved` (retrievable). `verify_document(id, False)` demotes them.
- `delete_document(id)`: removes document metadata and all chunk vectors from SQLite + FAISS.
- Local paths are validated through `PathGuard`.

### 3. Dataset Builder (`DatasetBuilder`)
`build()` → content-addressed version (`sha256` prefix of canonical manifest):
- Sources **only** `approved_for_learning=1` message pairs, approved corrections, and `verified=1` document chunks.
- Applies `PIIRedactor` when `XIONA_REDACT_PII_IN_DATASETS=true`; records per-type redaction counts.
- Deduplicates normalized texts; deterministic train/val split; writes `train.jsonl`, `val.jsonl`, `dpo.jsonl`, `documents.jsonl`, `manifest.json`.
- Idempotent: unchanged inputs return the identical version (`deduplicated=True`). Raises `ValueError` when zero approved samples exist.

### 4. Knowledge Update Without Retraining
`knowledge_update_without_retraining(title, text, verified=True, test_query=None)`
- Immediately indexes verified chunks into semantic memory (embedded + FAISS persisted).
- If `test_query` is supplied, runs retrieval before and after and reports `new_knowledge_retrieved_at_rank1` and top results. Verified in tests to hit rank 1 immediately (`<10 ms`).

### 5. Training Jobs & Promotion Gate (`start_training_job`, `cancel_job`, `get_job`)
- Runs in a background thread; persists state/progress in SQLite `training_runs`.
- Modes: `from_scratch`, `lora`, `full_finetune` (latter two require a XIONA-native `base_model_id`).
- Default architecture scales with hardware profile (small arch on Profile A).
- **Adaptive sequence length & parent architecture:** fine-tuning (`lora` / `full_finetune`) inherits `d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `d_ff`, `max_seq_len`, and `tie_embeddings` from the parent checkpoint's `config.json` and reuses its tokenizer. `seq_len` automatically clamps down (min 8) to fit small personal datasets instead of crashing or padding train into val.
- **Promotion gate (leak-proof):** after training, compares `metrics_after.val_loss` against `metrics_before.val_loss` (for fine-tuning: base model evaluated on the same val split before LoRA changes logits). Promotion requires **all three**:
  1. `val_is_holdout=True` — a genuine held-out validation split exists. If a dataset has only 1 sample (empty val split), metrics are marked `val_is_holdout=False` as a train-only diagnostic and **auto-promotion is refused** (train memorization is never reported as validation gain).
  2. `val_loss_after < val_loss_before - 1e-4` and the job was not cancelled.
  3. `auto_promote=True` — only then is the export registered via `ModelManagementSystem.register_xiona_export` with `XIONA_FROM_SCRATCH` / `XIONA_FINE_TUNED` provenance and `base_model` lineage.
  Every job report includes `promotion_gate.reason`, `val_is_holdout`, `requested_seq_len` / `effective_seq_len`, and `auto_promoted`.

### 6. Objective Evaluations (`evals.py`, `run_evaluations`)
- **Language detection:** 36 native sentences across 12 Tier-1 languages → accuracy, macro-F1, per-language precision/recall/F1.
- **Memory retrieval:** 8 multilingual queries over known distractor+target sets → Recall@3, MRR@3, nDCG@3 + explicit `is_semantic_neural` flag and note on lexical vs neural limits.
- **Generation QA (`evaluate_generation`):** 6 deterministic prompts (`en`/`fa`/`ar`/`de`/`fr`/`es`) against the currently loaded model with exact expected answers + real tok/s.

## Measured Results (reference VM)
- Detection accuracy / macro-F1: **1.0000 / 1.0000**.
- Retrieval Recall@3 / MRR@3 / nDCG@3: **1.000 / 1.000 / 1.000**.
- Full approved → dataset → train → gate → load → ONNX+INT8 cycle passes in `tests/test_api.py`.

## Honest Limitation
`learning.gguf_weight_finetuning` is reported **unavailable by design**: `.gguf` files are quantized inference graphs, not trainable FP16/BF16 masters. Fine-tuning external models requires their original safetensors and sufficient RAM.
