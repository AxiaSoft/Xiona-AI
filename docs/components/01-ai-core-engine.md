# 01 — AI Core Engine

**Source:** `src/xiona/core/{orchestrator,registry,events,config}.py`, `src/xiona/contracts/`
**Primary class:** `XionaCore(XionaComponent)`
**Status:** ✅ Available (always local, zero optional dependencies)

## Responsibility
Owns component lifecycle, dependency wiring, the event bus, and the end-to-end chat turn pipeline across all other engines. It is the single entry point used by FastAPI, the CLI, and benchmarks.

## Public Interface
```python
core = XionaCore(settings: XionaSettings)
await core.start(auto_load_model: bool = True)
await core.stop()

result: dict = core.chat(req: ChatTurnRequest, stop_event: threading.Event | None = None)
async for event in core.chat_stream(req: ChatTurnRequest, stop_event: threading.Event | None = None):
    ...  # {"event": "meta"|"delta"|"done"|"error", "data": {...}}

core.full_capabilities() -> list[CapabilityStatus]
core.full_health() -> list[HealthReport]
```

`ChatTurnRequest` fields: `message`, `session_id`, `request_id`, `language` (`"auto"` or code), `use_memory`, `memory_top_k`, `memory_kinds`, `approved_for_learning`, `auto_load_model`, `params: GenerationParams`.

## Key Behaviors
- **Explicit memory fast path:** pure `Remember that …` commands (in 12 Tier-1 languages) save an approved personal memory and return a deterministic native-language confirmation (`generated_by="memory_engine (deterministic)"`, `provenance=None`) without invoking an LLM.
- **No-fabrication guarantee:** if no model can be loaded within the live RAM budget, non-memory turns raise `NoModelAvailableError` (HTTP 503).
- **Cooperative & disconnect-safe streaming:** decoding runs in a `xiona-decode` worker thread; `stop_event` is checked between tokens in every backend. Client disconnects (`GeneratorExit` / `CancelledError`) join the worker under `asyncio.shield`, drain already-decoded tokens, persist the partial turn with `finish_reason="cancelled"`, and return without yielding after close.
- **Exact usage telemetry:** reads `backend.last_usage` (prompt tokens, completion tokens, TTFT, prefill tok/s, pure decode tok/s) instead of estimating from characters.
- **Auto-compaction:** invokes `memory.summarize_session` when short-term history grows past the session window.

## Event Bus & Registry
- `EventBus.subscribe(topic, handler)` / `await publish(topic, payload)` / `recent(limit)`; topic `"*"` receives all events.
- `ComponentRegistry` starts/stops all 13 components in order and aggregates capability/health reports.

## Configuration (`XionaSettings.from_env()`)
`XIONA_DATA_DIR`, `XIONA_MODELS_DIR`, `XIONA_PROFILE`, `XIONA_NETWORK_MODE`, `XIONA_API_TOKEN`, `XIONA_ALLOWED_ROOTS`, `XIONA_ENCRYPT_PERSONAL_MEMORY`, `XIONA_REDACT_PII_IN_DATASETS`, `XIONA_HOST`, `XIONA_PORT`.

## Tests & Verification
- `tests/test_api.py`: `/chat` 503 without model, deterministic SSE memory command, full turn streaming, and `test_midstream_disconnect_persists_partial_turn`.
- Playwright `scripts/verify_ui.py`: English SSE turn, Stop cancellation, Persian RTL memory turn.
