# 11 — Model Management System

**Source:** `src/xiona/inference/manager.py` and XIONA inference backends
**Primary class:** `ModelManagementSystem(XionaComponent)`
**Status:** Active, restricted to verified XIONA family checkpoints

## Responsibility

Discover, verify, load, and unload checkpoints owned by XIONA. A UI filter is not a security boundary: the manager independently enforces provenance, model-family, architecture, and base-model lineage checks for inventory, loading, and auto-load.

## Product allow-list

A checkpoint is eligible only when its manifest declares all of the following:

- `provenance: XIONA_FROM_SCRATCH`
- `model_family_id: xio` or `xode` (the only currently supported from-scratch text pilots)
- `architecture: XionaTransformer`
- `base_model: null`

The manifest must exist locally, the backend must be a XIONA Torch/ONNX backend, and the checkpoint must pass the normal path and RAM guards. Hoto and Dio remain planned; neither is currently loadable. No family has a released version: `v1.0` is a roadmap target only, not a claim that a release or trained checkpoint exists.

Third-party GGUF catalog entries, arbitrary local GGUF imports, fine-tuned external models, and third-party neural-translation weights are not listed, downloadable, registered, auto-loaded, or usable for generation. `/models/download` and `/models/register` return **403**. The CLI exposes no import or download commands.

## Public interface

- `list_models() -> list[ModelDescriptor]` — exposes only installed checkpoints that pass the provenance gate; annotates RAM fit and active state.
- `get_descriptor(model_id)` — resolves only listed eligible checkpoints.
- `load_model(model_id, n_ctx=None)` — rechecks provenance, resolves the path through `PathGuard`, unloads a different active model, checks live RAM, loads the supported XIONA backend, and audits the event.
- `unload_model() -> bool` — frees the active backend and refreshes hardware state.
- `auto_load_best()` — selects only an installed XIONA family checkpoint that fits the live RAM budget.
- `register_xiona_export(export_dir)` — accepts only from-scratch Xio/Xode exports with no base model.
- `download_catalog_model(...)` and `register_external_path(...)` — fail closed with `PermissionError`.

The chat page exposes model selection and loading. The Models panel is for inventory, checkpoint status, and administration; it does not offer third-party downloads.

## Verification

`tests/test_api.py` verifies that third-party download/import endpoints are blocked. `tests/test_model_family.py` checks the family registry and from-scratch corpus policy. The complete backend test suite requires the project runtime dependencies, including FastAPI and PyTorch.
