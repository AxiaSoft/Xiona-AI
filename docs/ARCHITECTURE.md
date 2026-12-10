# XIONA Architecture

## 1. Design Goals

1. **Strict modularity:** each of the 13 components depends only on `xiona.contracts` and explicit constructor dependencies—no circular imports, no global singletons.
2. **Local-first & offline-safe:** zero mandatory network calls. Optional heavy runtimes (`torch`, `llama_cpp`, `faiss`, `diffusers`, `faster_whisper`, `onnxruntime`) are imported lazily inside the component that uses them.
3. **Honest degradation:** every component reports `capabilities() -> list[CapabilityStatus]` and `health() -> HealthReport`. Missing runtimes or weights disable only that capability, never fabricate output.
4. **Explicit provenance & consent:** model lineage, memory approval state, and learning opt-in are first-class schema fields enforced at the engine layer (not just hidden in the UI).

## 2. Layered Dependency Graph

```
                 ┌─────────────────────────────────────────┐
                 │  React + TypeScript SPA  (apps/web)     │
                 │  CLI (xiona.cli)  ·  OpenAPI clients    │
                 └───────────────────┬─────────────────────┘
                                     │ HTTP / SSE (relative /api/v1)
                 ┌───────────────────▼─────────────────────┐
                 │  FastAPI Server (server/app.py, routes) │
                 │  Auth · Error mapping · CancelRegistry  │
                 └───────────────────┬─────────────────────┘
                                     │ calls
                 ┌───────────────────▼─────────────────────┐
                 │  AI Core Orchestrator (XionaCore)       │
                 │  ComponentRegistry · EventBus           │
                 └───┬──────┬──────┬──────┬──────┬─────────┘
                     │      │      │      │      │
        ┌────────────▼─┐ ┌──▼────┐ ▼────┐ ▼────┐ ▼──────────────┐
        │ Multilingual │ │Memory │ │LLM │ │NN  │ │ Multimodal   │
        │  + Reasoning │ │+Learn.│ │Lang│ │+Inf│ │ Image/STT/   │
        │              │ │       │ │    │ │    │ │ TTS/Vision   │
        └──────────────┘ └──┬────┘ └─┬──┘ └─┬──┘ └──────┬───────┘
                            └────────┼──────┼───────────┘
                        ┌────────────▼──────▼───────────┐
                        │ Hardware Optimization Engine  │
                        │ Security & Privacy Layer      │
                        │ (PathGuard, SecretBox, PII,   │
                        │  Authenticator, AuditLog)     │
                        └───────────────────────────────┘
```

## 3. Contracts (`src/xiona/contracts/`)

- **`XionaComponent` (ABC):** `attach_bus(bus)`, `async start()`, `async stop()`, `capabilities()`, `health()`.
- **`BaseLanguageBackend` (ABC):** implemented independently by `LlamaCppBackend` (external GGUF), `TorchXionaBackend` (XIONA-native PyTorch), and `OnnxXionaBackend` (XIONA-native ONNX Runtime).
  - `load(model_path, **options)`, `unload()`, `is_loaded`, `tokenize(text)`, `count_tokens(text)`
  - `generate(prompt, params, stop_event) -> GenerationResult`, `stream(...) -> Iterator[str]`
  - Chat-native backends also expose `generate_messages(...)` / `stream_messages(...)` and `last_usage: UsageStats | None`.
- **`BaseMemoryEngine` (ABC):** `remember`, `retrieve`, `forget`, `set_status`.
- **`BaseReasoningEngine` (ABC):** `plan(query, context)`.
- **Multimodal ABCs:** `BaseImageEngine.generate`, `BaseSTTEngine.transcribe`, `BaseTTSEngine.synthesize`, `BaseVisionEngine.describe`.
- **Enums:**
  - `ProfileName`: `low_end`, `standard`, `high_performance`
  - `ModelProvenance`: `EXTERNAL_PRETRAINED`, `EXTERNAL_FINE_TUNED`, `XIONA_FROM_SCRATCH`, `XIONA_FINE_TUNED`
  - `MemoryKind`: `personal`, `semantic`, `episodic`, `summary`, `short_term`
  - `MemoryStatus`: `approved`, `pending`, `rejected`
- **`UsageStats`:** `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_seconds` (TTFT), `generation_seconds` (pure decode), `time_to_first_token_seconds`, `prefill_tokens_per_second`, `tokens_per_second` (pure decode).

## 4. Turn Lifecycle in `XionaCore`

### 4.1 Preparation (`_prepare_turn`)
1. Validate/create session (`memory.ensure_session`).
2. Detect language (`multilingual.detect`) unless `req.language` pins a supported code; resolve response language.
3. Extract memory signals (`memory.extract_from_user_message`):
   - Explicit commands (`Remember that …`, `یادت باشه که …`, `احفظ أن …`, `Merke dir, dass …`) → saved immediately as `approved` `personal` memories.
   - Implicit self-disclosures (`I prefer …`, `شهر محل زندگی من …`) → saved as `pending` candidates, returned in metadata for UI approval.

### 4.2 Deterministic memory-command fast path
If the turn is a pure explicit memory command with no remaining question (`cleaned_query == ""`), XIONA responds with a deterministic native-language confirmation across all 12 Tier-1 languages (`generated_by="memory_engine (deterministic)"`, `provenance=None`) and persists the turn without loading or invoking an LLM. If a follow-up question is present, the saved fact is available to retrieval on the same turn.

### 4.3 Backend resolution & RAM gate (`_ensure_backend`)
- If no backend is loaded and `auto_load_model=True`, `models.auto_load_best()` picks the largest catalog/registered model that fits the live RAM budget and matches profile quantization preferences.
- If no model fits or none is installed, raises `NoModelAvailableError` → HTTP **503** (`code="no_model_available"`). XIONA never fabricates an AI reply.

### 4.4 Context assembly & reasoning (`_build_context`)
1. `memory.retrieve(cleaned_query, k, kinds, session_id)` — only `approved` memories are eligible; personal memories are decrypted in memory after authorization.
2. `memory.get_short_term(session_id)` — recent messages + prior compaction summary.
3. `reasoning.plan(...)` + `reasoning.build_directive(...)` — adaptive passes bounded by `ProfileSpec.reasoning_passes`.
4. `language.build_system_prompt(...)` — includes language/RTL directive, reasoning directive, and delimited untrusted memory block.
5. `language.assemble(...)` — fits summary → memories → recent turns inside `min(profile.effective_n_ctx, backend.n_ctx) - max_new_tokens` using the real backend tokenizer, recording truncation warnings.

### 4.5 Generation & streaming (`chat` vs `chat_stream`)
- `chat()` runs synchronous generation and returns a full `ChatTurnResult`.
- `chat_stream()` runs backend token decoding in a dedicated `xiona-decode` worker thread bridged to an `asyncio.Queue`:
  - Emits `meta` (session ID, provenance, detection, memories used, pending candidates, reasoning steps, warnings).
  - Emits `delta` chunks as decoded text arrives.
  - Emits `done` with persisted message IDs, `finish_reason` (`stop` | `length` | `cancelled`), and exact `UsageStats`.
- **Cancellation & disconnect safety:**
  - `POST /chat/cancel` sets a per-`request_id` `threading.Event` checked between tokens in all three backends.
  - If the HTTP client aborts the SSE socket (`GeneratorExit` / `CancelledError`), `chat_stream` sets `stop_event`, joins the worker thread under `asyncio.shield`, drains remaining decoded tokens, persists the partial turn with `finish_reason="cancelled"`, and returns **without yielding further events**.
- **Session compaction:** when short-term history exceeds the session threshold, `_maybe_compact` summarizes older turns via `TextRankSummarizer` (or LLM on higher profiles) into a `summary` memory and trims raw context usage while keeping full history in SQLite.

## 5. Event Bus & Audit

`EventBus` (`core/events.py`) supports sync/async subscribers and keeps a bounded ring buffer of recent events (`GET /api/v1/system/events`). Security-sensitive state transitions (`model.loaded`, `model.unloaded`, `memory.status_changed`, `dataset.built`, `training.completed`, `document.verified`, `download.consented`) are also written to the append-only SQLite `audit_log` table via `security/audit.py`.

## 6. On-Disk Layout

```
data/                          # XIONA_DATA_DIR (default ./data; gitignored)
├── xiona.db                   # SQLite WAL: sessions, messages, memories, vector_map,
│                              #   feedback, documents, datasets, training_jobs, audit_log
├── vectors/
│   └── memory.index           # Encrypted (enc:v1:) FAISS / NumPy index snapshot + id map
├── keys/
│   └── personal_memory.key    # 0600 Fernet key (auto-generated on first encrypted write)
├── datasets/<version>/        # manifest.json, train.jsonl, val.jsonl, dpo.jsonl, documents.jsonl
├── checkpoints/<model_id>/    # config.json, model.safetensors, tokenizer.json, metrics.json,
│                              #   xiona_model.json, model.onnx, model.int8.onnx
└── artifacts/                 # Generated images / synthesized WAVs (served under /artifacts/*)

~/.cache/xiona/models/         # XIONA_MODELS_DIR
├── *.gguf                     # External pretrained LLMs
├── diffusion/<ckpt>/          # Local Diffusers checkpoints (model_index.json)
├── whisper/                   # faster-whisper snapshots or ggml-*.bin
├── voices/                    # Piper <voice>.onnx + <voice>.onnx.json
└── vision/                    # VLM <model>.gguf + <mmproj>.gguf pairs
```
