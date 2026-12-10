# XIONA REST & Streaming API Reference

- **Base URL:** `/api/v1` (same origin as the web UI; interactive OpenAPI docs at `/api/docs`).
- **Auth:** when `XIONA_API_TOKEN` is set, all `/api/v1/*` endpoints require `Authorization: Bearer <token>`. Without it, returns **401**.
- **Content type:** `application/json` except file upload (`multipart/form-data`) and audio synthesis (`audio/wav` / file artifact).

## Error Envelope & Status Mapping

```json
{ "detail": "Estimated 1500 MB exceeds safe RAM budget 895 MB (available=1444 MB)...", "code": "memory_error" }
```

| HTTP | Trigger | `code` |
|---|---|---|
| 401 | Missing/invalid bearer token | `unauthorized` |
| 403 | `PathViolationError`, `PermissionError`, or online download without `confirm_online=true` / `strict` network mode | `forbidden` |
| 404 | Unknown session/memory/document/model/job ID | `not_found` |
| 422 | Pydantic validation error or invalid domain argument (`ValueError`) | `validation_error` / `bad_request` |
| 503 | `NoModelAvailableError` (no loadable model — never faked) or unavailable engine (`RuntimeError`) | `no_model_available` / `service_unavailable` |
| 507 | `MemoryError` from the live RAM gate | `memory_error` |

---

## 1. System & Hardware

| Method | Path | Body / Query | Returns |
|---|---|---|---|
| GET | `/system/status` | — | `{name, version, started, uptime_seconds, network_mode, auth_enabled, hardware, profile, models, memory}` |
| GET | `/system/capabilities` | — | `{capabilities: CapabilityStatus[], available_count, total_count}` |
| GET | `/system/health` | — | `{status: "ok"\|"warn"\|"error", reports: HealthReport[]}` |
| POST | `/system/profile` | `{"profile": "auto"\|"low_end"\|"standard"\|"high_performance"}` | `{profile: ActiveProfile}` |
| GET | `/system/events` | `?limit=50` | Recent `EventBus` events |
| GET | `/system/languages` | — | Curated Tier-1/Tier-2 registry with native names, scripts, RTL flags |
| POST | `/system/detect-language` | `{"text": "..."}` | `{language, confidence, script, rtl, method, alternatives}` |
| POST | `/system/translate` | `{"text", "source_lang", "target_lang"}` | Translated text + backend metadata, or **503** if local weights absent |
| GET | `/system/audit` | `?limit=12` (max 500) | `{entries: [...]}` |

---

## 2. Chat, Streaming & Sessions

### `POST /chat`
```json
{
  "message": "What is 17 * 6? Answer with just the number.",
  "session_id": null,
  "request_id": "optional-uuid",
  "language": "auto",
  "use_memory": true,
  "memory_top_k": 5,
  "approved_for_learning": false,
  "auto_load_model": true,
  "params": { "max_tokens": 256, "temperature": 0.0, "top_p": 0.9, "top_k": 40, "repeat_penalty": 1.1, "stop": [] }
}
```
Returns `200` with `{session_id, user_message_id, message_id, text, model_id, provenance, generated_by, finish_reason, language, rtl, detection, memories_used, pending_memory_candidates, approved_memory_ids, reasoning_steps, usage, context, compaction, warnings, total_seconds}`.

### `POST /chat/stream` (Server-Sent Events)
Accepts the same JSON body as `/chat`. Emits `text/event-stream` blocks:

```text
event: meta
data: {"session_id":"...","model_id":"xio-pilot-example","provenance":"XIONA_FROM_SCRATCH","generated_by":"llm:torch_xiona","language":"en","rtl":false,"memories_used":[...],"pending_memory_candidates":[],"approved_memory_ids":[],"reasoning_steps":[...],"warnings":[]}

event: delta
data: {"text":"102"}

event: done
data: {"session_id":"...","user_message_id":"...","message_id":"...","finish_reason":"stop","usage":{"prompt_tokens":103,"completion_tokens":5,"total_tokens":108,"time_to_first_token_seconds":0.12,"prefill_tokens_per_second":850.0,"tokens_per_second":32.05},"total_seconds":0.31}
```
On domain errors mid-stream: `event: error` with `data: {"error": "...", "type": "..."}`.

### `POST /chat/cancel`
Body: `{"request_id": "...", "session_id": "..."}`. Sets the cooperative `stop_event` checked between tokens. Partial tokens already generated are persisted with `finish_reason="cancelled"`. Closing the browser connection has the same persistence guarantee.

### Session management
| Method | Path | Notes |
|---|---|---|
| GET | `/sessions?limit=40` | `{sessions: [{id, title, language, message_count, created_at, updated_at}]}` |
| GET | `/sessions/{id}/messages` | `{messages: [...]}` (decrypted usage/metadata JSON) |
| DELETE | `/sessions/{id}?delete_memories=true` | Deletes session messages and session-scoped memories |
| POST | `/sessions/{id}/summarize` | Body `{keep_recent_messages: 4}` → compacts older turns into a `summary` memory |

---

## 3. Memory

| Method | Path | Body / Query |
|---|---|---|
| GET | `/memories` | `?kind=personal&status=approved&limit=200` → `{memories, count, stats}` |
| POST | `/memories` | `{content, kind="personal", status?, session_id?, language?, metadata?}` → **201** |
| GET | `/memories/{id}` | Single memory object |
| PATCH | `/memories/{id}` | `{content}` — re-embeds on content change |
| POST | `/memories/{id}/status` | `{status: "approved"\|"pending"\|"rejected"}` — non-approved items are removed from retrieval index |
| DELETE | `/memories/{id}` | Removes from SQLite + FAISS and persists snapshot |
| POST | `/memories/search` | `{query, k=5, kinds?, session_id?}` → `{results: RetrievedMemory[]}` |
| POST | `/memories/rebuild-index` | Reconciles FAISS index from all `approved` SQLite rows |

---

## 4. Models

| Method | Path | Body / Notes |
|---|---|---|
| GET | `/models` | `{models: ModelDescriptor[], active_model_id}` — includes `provenance`, `installed`, `fits_current_budget`, `estimated_ram_mb` |
| POST | `/models/load/{model_id}` | `{n_ctx?: int}` — unloads any other active model first, re-checks live RAM gate (**507** if over budget) |
| POST | `/models/unload` | Releases backend, calls `gc.collect()` + `malloc_trim(0)` on Linux |
| POST | `/models/download` | **403** — third-party model downloads are disabled |
| POST | `/models/register` | **403** — external model registration is disabled |

`GET /models` lists only installed, verified Xio/Xode checkpoints from random initialization. `POST /models/load/{model_id}` rejects anything outside that allow-list; no released family version is currently available.
| POST | `/models/export-onnx` | `{model_id, quantize_int8: true}` — exports a XIONA-native checkpoint to ONNX (+INT8) with numerical max-diff verification |

---

## 5. Continuous Learning & Evaluation

| Method | Path | Body / Notes |
|---|---|---|
| POST | `/learning/feedback` | `{message_id, rating: -1..5, correction?, reasons?, approve_for_learning: bool}` — negative rating + correction creates SFT + DPO pair |
| GET | `/learning/feedback` | `?limit=100` |
| POST | `/learning/approve-messages` | `{message_ids: [...], approved: bool}` |
| POST | `/learning/documents/ingest` | `multipart/form-data`: `file`, `verified=false`, `title?` (`.pdf`, `.md`, `.txt`, `.html`, `.csv`, `.json`) |
| POST | `/learning/documents/ingest-path` | `{path}` or `{text, title}` plus `verified=false` — local paths guarded by `PathGuard` |
| GET | `/learning/documents` | `{documents: [...]}` |
| POST | `/learning/documents/{id}/verify` | `{verified: bool}` — promotes/demotes chunks between `approved` and `pending` |
| DELETE | `/learning/documents/{id}` | Deletes document + all chunk vectors |
| POST | `/learning/datasets/build` | `{include_conversations=true, include_corrections=true, include_documents=true, val_fraction=0.1}` → PII-redacted, deduplicated, SHA-256 versioned dataset manifest (**422** if no approved data) |
| GET | `/learning/datasets` | `{datasets: [...]}` |
| POST | `/learning/train` | `{dataset_version?, mode: "from_scratch"\|"full_finetune"\|"lora", base_model_id?, steps=200, vocab_size=4000, learning_rate=1e-3, lora_rank=8, lora_alpha=16.0, auto_promote=true, arch_overrides?}` → `{job_id, status: "queued"}` |
| GET | `/learning/jobs` / `/learning/jobs/{id}` | Job state, progress history, metrics before/after, `promotion_gate`, `registered_model_id` |
| POST | `/learning/jobs/{id}/cancel` | Cooperative training cancellation between steps |
| POST | `/learning/evaluate` | `{include_generation: bool}` → language detection F1 per language, retrieval Recall@3/MRR@3/nDCG@3, optional real 6-prompt LLM QA (`generation_qa` omitted in fast mode) |
| POST | `/learning/knowledge-update` | `{title, text, verified: true, test_query?: str}` → immediate verified semantic memory update + rank-1 retrieval proof |

---

## 6. Multimodal (honest 503 when local backend/weights absent)

| Method | Path | Body / Notes |
|---|---|---|
| GET | `/multimodal/styles` | Style presets for the prompt compiler (always available) |
| GET | `/multimodal/voices` | Installed local Piper voices |
| POST | `/multimodal/upload-image` | `multipart/form-data`: `file` (png/jpg/jpeg/webp ≤ 20 MB) → `{path, bytes}` inside `data/uploads` (for img2img/inpainting) |
| POST | `/multimodal/image` | `{prompt, negative_prompt="", style="none", width=512, height=512, steps=4, guidance_scale=0.0, seed?, model_dir?, init_image_path?, mask_image_path?, strength=0.75, allow_low_end_override=false}` → `text2img` / `img2img` (`init_image_path`) / `inpaint` (both paths); writes to `data/artifacts/`, returns `/artifacts/...` URL |
| POST | `/multimodal/transcribe` | `multipart/form-data`: `file` (≤ 50 MB), `language?` |
| POST | `/multimodal/tts` | `{text, voice?, length_scale=1.0}` → local WAV artifact + duration / RTF |
| POST | `/multimodal/vision` | `multipart/form-data`: `file` (png/jpg/jpeg/webp), `question?` → local VLM (`llama.cpp` mmproj) description |
