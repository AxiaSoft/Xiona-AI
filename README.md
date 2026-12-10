<div align="center">
  <img src="docs/brand/xiona-logo.png" alt="XIONA logo" width="180" />
</div>

# XIONA AI — Independent, Adaptive, Offline-First Local AI Ecosystem

XIONA is a modular, local-first AI workspace—not a wrapper around a cloud API. It combines **XIONA-owned text generation**, persistent user-approved memory, verifiable learning tools, adaptive hardware profiles, multilingual detection with RTL UI, and local privacy controls behind independent component interfaces. Image, video, speech, and vision generation/recognition remain unavailable until their own XIONA models exist.

> **Current model provenance policy (non-negotiable)**
> - Product inference accepts only verified Xio/Xode checkpoints trained from random initialization, with no base model. External-pretrained, externally fine-tuned, and fine-tuned checkpoints are not listed or loadable.
> - GGUF import, third-party downloads, and third-party neural-translation weights are disabled at both the API and manager layers.
> - No family has a released version or trained product checkpoint yet. UI labels `v1.0` are explicitly roadmap targets, not released versions. Unavailable capabilities are reported honestly; no fake model output is generated.

![XIONA Chat — English](docs/screenshots/03_chat_en_active.png)

The web workspace is built with **Glisse 1.0.2** Liquid Glass controls, a stroke **SVG icon system**, and same-origin **aurora backdrops** themed with XIONA's golden palette in **warm-obsidian dark** and **warm-ivory light** (WCAG AA checked, bronze filled actions). It adapts from a desktop glass rail to a **tablet slide-over drawer** and a **phone liquid bottom-tab bar with labeled model cards (≤ 1340px)**, in both LTR and RTL (Persian / Arabic) with aligned lenses and sliders. Glisse tokens, component rules, breakpoints, PWA icons, and asset regeneration are documented in [`docs/UI_BRANDING.md`](docs/UI_BRANDING.md).

---

## 1. Quick Start

### Requirements
- Python ≥ 3.10 (tested on Python 3.13, Debian 13, x86_64)
- Node.js ≥ 18 (only needed to build the React web UI; prebuilt `apps/web/dist` can be served directly)
- CPU-only machines fully supported; GPU optional

> **راهنمای گام‌به‌گام فارسی نصب و انتشار:** لوکال‌هاست (لینوکس / macOS / Windows + WSL2)، شبکه محلی LAN، **VPS با systemd + Nginx/Caddy + HTTPS**، وضعیت واقعی **هاست اشتراکی cPanel/DirectAdmin**، بکاپ‌گیری و عیب‌یابی در **[`docs/INSTALL_FA.md`](docs/INSTALL_FA.md)** آمده است.

### Install (CPU-first)
```bash
python3 -m venv .venv
source .venv/bin/activate

# Core runtime + FAISS + PDF ingestion
pip install -e ".[vectors,docs,dev]"

# XIONA-native Transformer training + ONNX export / INT8 quantization
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[nn,onnx]"
```

### Build the Web UI
```bash
cd apps/web
npm install
npm run build
cd ../..
```

### XIONA family checkpoints only
```bash
xiona models list
```
Only verified Xio/Xode checkpoints trained from random initialization can be loaded. No released `vN.N` model version or trained family checkpoint is currently available; `v1.0` labels in the UI are explicitly targets, not releases. Third-party model downloads, GGUF imports, and external translation weights are disabled. To prepare an independent pilot, review a rights-cleared corpus manifest and use `xiona family train xio|xode`; see [Continuous Learning](#5-verifiable-continuous-learning).

### Run
```bash
xiona serve --host 0.0.0.0 --port 8420
# Web UI:      http://localhost:8420/
# OpenAPI:     http://localhost:8420/api/docs
# Health:      http://localhost:8420/api/v1/system/health
```
CLI chat / REPL (works offline once a model is installed):
```bash
xiona status
xiona chat "What is 17 * 6?" --temp 0
xiona chat --repl
xiona chat "Remember that I prefer concise technical answers."
xiona benchmark
```

---

## 2. Architecture & The 13 Components

All components implement `XionaComponent` (`start`, `stop`, `capabilities`, `health`) and communicate through typed Pydantic contracts (`src/xiona/contracts/`) and an in-process `EventBus`. `XionaCore` (`src/xiona/core/orchestrator.py`) wires them together; FastAPI (`src/xiona/server/`), the `xiona` CLI, and the React SPA all call the same `XionaCore` instance.

| # | Component | Module | Key capabilities | Status on reference VM |
|---|---|---|---|---|
| 1 | **AI Core Engine** | `core/`, `contracts/` | Component registry, event bus, turn lifecycle, SSE streaming, disconnect-safe cancellation & partial persistence | ✅ Active |
| 2 | **Language Processing Engine** | `language/` | Token-aware context window fitting, native vs XIONA ChatML templates, untrusted-memory delimiters | ✅ Active |
| 3 | **Neural Network Infrastructure** | `nn/` | Custom lossless ByteLevel-BPE tokenizer, GQA + RoPE + RMSNorm + SwiGLU Transformer, AdamW + cosine trainer, LoRA + exact merge, ONNX + INT8 export | ✅ Active |
| 4 | **Reasoning Engine** | `reasoning/` | Query classification, profile-gated multi-pass planning, grounded-answer directives | ✅ Active |
| 5 | **Continuous Learning Engine** | `learning/` | Approved turns, thumbs/corrections → SFT + DPO, PDF/MD/HTML/CSV/TXT ingestion, SHA-256 versioned datasets, gated training jobs, no-retrain knowledge updates, measurable evals | ✅ Active |
| 6 | **Long-Term Memory Engine** | `memory/` | Short-term + episodic + semantic + personal memory, SQLite WAL, FAISS exact IP search, TextRank session compaction, approve/reject/delete | ✅ Active |
| 7 | **Multilingual Processing Engine** | `multilingual/` | Script + lexical detection, RTL detection, curated ISO language registry | ✅ Detection/RTL; neural translation disabled until a XIONA-owned model exists |
| 8 | **Image Generation Engine** | `multimodal/image_engine.py` | Hoto family integration point; external Diffusers checkpoints blocked | ⚠️ Unavailable until XIONA Hoto is trained |
| 9 | **Speech Recognition Engine** | `multimodal/stt_engine.py` | XIONA speech-model integration point; external Whisper weights blocked | ⚠️ Unavailable |
| 10 | **Text-to-Speech Engine** | `multimodal/tts_engine.py` | XIONA speech-model integration point; external Piper voices blocked | ⚠️ Unavailable |
| 11 | **Model Management System** | `inference/` | Xio/Xode manifest verification, from-scratch provenance gate, live RAM checks, load/unload | ✅ Active; external import/download disabled |
| 12 | **Hardware Optimization Engine** | `hardware/` | CPU ISA (AVX2/AVX-512/VNNI), cgroup/affinity-aware CPU & RAM probing, RAM watchdog, Profiles A/B/C, context degradation | ✅ Active (Profile A, CPU) |
| 13 | **Security & Privacy Layer** | `security/` | Fernet authenticated encryption at rest, `PathGuard` traversal/symlink protection, PII redaction (Luhn-aware), bearer auth, append-only audit log, strict network mode | ✅ Active |

Detailed per-component interfaces, data flows, and enablement steps live in [`docs/components/`](docs/components/README.md) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

**Current inference availability:** no trained Xio/Xode product checkpoint is included, so language generation remains unavailable until one is trained from a permitted corpus. Third-party model alternatives are intentionally blocked.

---

## 3. Adaptive Hardware Profiles

| Profile | Auto-selected when | Context | Quantization preference | Execution policy |
|---|---|---|---|---|
| **A — Low-End** | < 8 GB RAM or ≤ 4 cores / 1–2 phys cores | 2048 (1024 under critical pressure) | `Q4_K_M`, `Q4_0`, `Q5_K_M`, `INT8` | Sequential slots, conservative batch (128), image gen disabled |
| **B — Standard** | ≥ 8 GB available RAM & ≥ 6 effective cores | 4096 | `Q4_K_M`, `Q5_K_M`, `Q8_0` | Larger context, multilingual, optional local image gen |
| **C — High Performance** | ≥ 24 GB available RAM, ≥ 8 physical cores, GPU with ≥ 8 GB VRAM | 8192 | `Q8_0`, `Q5_K_M`, `Q4_K_M`, `F16` | GPU layer offload, parallel slots, high-res image gen |

- **Live RAM gate:** before every model load, `HardwareOptimizationEngine.can_allocate()` checks `estimated_ram <= available_ram * memory_budget_fraction` and enforces a 192 MB OS reserve. Blocked loads return HTTP **507** with exact numbers.
- **Memory pressure watchdog:** if available RAM drops below warn/critical thresholds, `n_ctx` and `max_new_tokens` automatically degrade without restarting.
- **Hardware policy:** thread and RAM budgets use cgroup/affinity-aware probes; any old third-party model throughput figures below are archived and are not available through the current product.
- **Lazy heavy imports:** `torch` is never imported on CPU-only startup just to probe GPUs, keeping idle RSS at **~82 MB** before model load.

---

## 4. Historical Benchmarks (Reference VM: 1P/2L Xeon @ 2.60 GHz, 1983 MB RAM, 0 swap, CPU-only)

> These figures predate the current provenance restriction. Third-party GGUF benchmarks are retained as historical measurements only; those models cannot be selected, loaded, or downloaded now.

Full reproducible artifacts: [`docs/BENCHMARK_RESULTS.md`](docs/BENCHMARK_RESULTS.md) and [`docs/benchmark_results.json`](docs/benchmark_results.json) (regenerate with `xiona benchmark`).

| Subsystem | Measured result |
|---|---|
| **Language detection** | **2,137 texts/s**; 12 Tier-1 languages (36 native sentences): **Accuracy 1.0000**, **Macro-F1 1.0000** |
| **Embeddings** | Hashed multilingual word+char TF-IDF (dim 4096): **1,483 texts/s** (honestly lexical, `is_semantic_neural=False`) |
| **Vector search** | FAISS `IndexIDMap2(IndexFlatIP)` exact k=5: **p50 0.589 ms / p95 0.680 ms**; 1000-vector add **9.45 ms** |
| **Full `remember()`** | SQLite WAL + index persist: **p50 5.60 ms / p95 9.61 ms** |
| **Retrieval quality** | 8 multilingual queries: **Recall@3 = 1.000**, **MRR@3 = 1.000**, **nDCG@3 = 1.000** |
| **Archived GGUF 0.5B Q4_K_M** (`n_ctx=2048`, external weights; unsupported now) | 1 thread: **14.62 tok/s** · 2 threads: **25.70 tok/s** · TTFT **~290 ms** · prefill **~136 tok/s** · RSS delta **~581 MB** |
| **XIONA from-scratch Transformer** (809,728 params) | Held-out val loss **6.3426 → 0.2098** (PPL **568.29 → 1.23**) in 2.65 s (**7,717 tok/s**); greedy output: `Local AI runs models on your own device without cloud APIs.` |
| **ONNX export & INT8** | Max \|logit diff\| vs PyTorch **5e-06**; size **3.741 MB → 1.305 MB** (2.87× smaller) |

### Honest multilingual proficiency: 0.5B vs 1.5B (7 languages, deterministic `temp=0`)

| Archived model (both `EXTERNAL_PRETRAINED`; no longer supported) | `en` | `fa` | `ar` | `de` | `fr` | `es` | `zh` | Score | Mean decode | Fresh RSS delta | Historical gate at measurement time |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|---:|---:|---|
| **Archived Qwen2.5-0.5B Q4_K_M** | ✅ `144` | ❌ `ایرانیه` | ✅ `باريس` | ✅ `Berlin` | ✅ `Tokyo` | ✅ `42` | ✅ `北京` | **6/7** | 18.75 tok/s | 580 MB | Unsupported by current policy |
| **Archived Qwen2.5-1.5B Q4_K_M** | ✅ `144` | ✅ `تهران` | ✅ `باريس` | ✅ `Berlin` | ✅ `Tokyo` | ✅ `42` | ✅ `北京` | **7/7** | 8.79 tok/s | 1,411 MB | Unsupported by current policy |

Archived takeaway from a pre-policy test only: these Qwen models were external pretrained weights and are no longer selectable or loadable in XIONA. The results do not describe current product availability; no Xio/Xode quality or coverage claim is made from them.

---

## 5. Verifiable Continuous Learning

XIONA separates **knowledge updates** (immediate, exact, no weight updates) from **parameter updates** (real gradient training):

1. **Explicit consent gates:**
   - Chat turns enter datasets **only** when the user checks *Approve this turn for learning* or clicks 👍 / submits a 👎 correction.
   - Documents are **pending** on ingest and invisible to retrieval until explicitly **verified**.
   - Implicit personal facts become **pending** memory candidates until approved.
2. **Versioned datasets:** `DatasetBuilder.build()` collects approved turns, correction pairs (SFT + DPO `chosen`/`rejected`), and verified documents; redacts PII (emails, phones, IPv4, API keys, Luhn-valid card numbers); deduplicates; and writes a deterministic train/val split content-addressed by **SHA-256**. Rebuilding with no data change returns the exact same version.
3. **Knowledge update without retraining:** `POST /api/v1/learning/knowledge-update` chunks and indexes verified facts into semantic memory immediately and proves retrieval by running your test query before/after (reports rank-1 hit).
4. **Real training + promotion gate:**
   - **From scratch (`XIONA_FROM_SCRATCH`):** trains a tokenizer and a GQA/RoPE Transformer from random init with AdamW + cosine schedule.
   - **LoRA fine-tuning (`XIONA_FINE_TUNED`):** injects rank-`r` LoRA adapters into attention/MLP projections of a prior XIONA checkpoint, trains only adapters, and verifies exact merge parity.
   - **Promotion gate:** a trained model is registered in the catalog **only if** a real held-out validation split exists (`val_is_holdout=True`), validation loss measurably improves over its starting baseline (`val_loss_after < val_loss_before - 1e-4`), and `auto_promote=True`. Single-sample / train-only runs never treat train memorization as validation gain; failed gates keep the checkpoint for inspection but do not promote it.
   - **Export:** one click exports FP32 ONNX (numerically verified against PyTorch) + dynamic INT8 quantized ONNX.

### Independent model family (initial build)

The family registry lives in `configs/model_families.json`. Bounded Xio and Xode text pilots train **only from random initialization** on a local, rights-reviewed corpus manifest; no external checkpoint or model-generated data is used. Xio accepts UTF-8 text/Markdown; Xode accepts common source-code extensions plus text/Markdown. The validator checks declared source/rights metadata, explicit train/validation splits, local path confinement, and SHA-256 hashes. It cannot independently establish legal permission. The current in-memory text pilot is capped at 4 MiB and is not a production-scale pretraining system. Hoto and Dio still need their modality-specific architectures, dataset loaders, trainers, and evaluation gates.

```bash
xiona family list
xiona family validate-corpus /path/to/xio-corpus-manifest.json
xiona family train xio --manifest /path/to/xio-corpus-manifest.json \
  --output /path/to/new-xio-pilot --steps 200 --vocab-size 8000 --device auto
xiona family train xode --manifest /path/to/xode-code-manifest.json \
  --output /path/to/new-xode-pilot --steps 200 --vocab-size 8000 --device auto
```

The downloadable third-party model catalog is intentionally empty. Only Xio, Xode, Hoto, and Dio are in scope as named product families.

The corpus manifest format and development gates are documented in [`docs/ROADMAP_MODELS_FA.md`](docs/ROADMAP_MODELS_FA.md). A pilot export is not automatically registered as an active product model.

![Learning & Evaluation](docs/screenshots/06_learning_panel.png)

---

## 6. Multilingual & RTL Workspace

- **Tier-1 priority languages:** `fa`, `en`, `ar`, `de`, `fr`, `es`, `zh`, `ja`, `ko`, `ru`, `tr`, `hi`.
- **Tier-2 curated + ISO-639 validation:** `it`, `pt`, `nl`, `pl`, `uk`, `ur`, `he`, `id`, `vi`, `th`, `bn`, `sw`, `tl`, plus `is_valid_code()` checks against the full ISO 639-1 set so new languages can be added via `configs/languages.yaml` (with native names, RTL flag, script hints, and FLORES-200 codes).
- **Disambiguation:** Arabic vs Persian vs Urdu, Russian vs Ukrainian, Chinese vs Japanese vs Korean, Latin-language stopword scoring, low-confidence fallback on uninformative ASCII.
- **UI localization & RTL:** `en`, `fa`, `ar`, `de`, `fr`, `es` UI dictionaries; `<html dir>` switches automatically and layout uses CSS logical properties. Code blocks, model IDs, and metrics stay `dir="ltr"` while message bodies use `dir="auto"`.

![Persian RTL Workspace](docs/screenshots/08_chat_fa_rtl.png)

---

## 7. Security, Privacy & Offline Guarantees

- **Strict offline default:** `XIONA_NETWORK_MODE=strict` blocks outbound downloads from XIONA code paths. Downloads require `allow_updates` AND explicit per-action `confirm_online=true` in the UI.
- **No cloud APIs, no telemetry:** no OpenAI/Anthropic/Google SDKs, no analytics, no external fonts/CDNs in the built SPA.
- **Encryption at rest:** personal memories and the FAISS vector snapshot are encrypted with **Fernet** (AES-128-CBC + HMAC-SHA256, encrypt-then-MAC, `enc:v1:` prefix). Key is generated with `O_CREAT | O_EXCL` and mode `0600` under `data/keys/`.
- **Approval isolation:** retrieval only injects `approved` memories and verified document chunks into prompts; retrieved memory text is wrapped in explicit untrusted-data delimiters in the system prompt.
- **Filesystem sandbox:** `PathGuard` resolves real paths and rejects `..` traversal and symlink escapes outside `XIONA_ALLOWED_ROOTS`.
- **XSS-safe UI:** assistant markdown/code/bold is rendered via React nodes (`SafeRichText`), never `dangerouslySetInnerHTML`.
- **Authentication:** set `XIONA_API_TOKEN` to require `Authorization: Bearer <token>` on all `/api/v1/*` routes (constant-time comparison).
- **Audit log:** model loads/unloads, memory moderation, dataset builds, training jobs, and online consents are recorded in an append-only SQLite audit table.

---

## 8. Testing & Verification

```bash
python -m pytest                       # 46 automated tests (~9–12 s on 2 vCPUs; stop `xiona serve` first on 2 GB hosts)
python scripts/verify_ui.py            # 19 functional Glisse/API/RTL E2E checks + clean console/network lists
python scripts/verify_responsive.py    # 14 responsive / Glisse lens+slider / gold-theme / brand / LTR+RTL groups
xiona benchmark                        # regenerates docs/benchmark_results.{json,md}
```

Coverage includes hardware profile selection/degradation, language and Arabic-script detection, memory/privacy protections, path/symlink traversal, lossless multilingual tokenizer round-trip, from-scratch training and ONNX/INT8 checks, learning/evaluation flows, SSE persistence, bearer auth, external-model API rejection, and multi-viewport (`320px`–`1440px`) dark/light + RTL overflow checks. See [`docs/TESTING.md`](docs/TESTING.md) and [`docs/UI_BRANDING.md`](docs/UI_BRANDING.md).

---

## 9. Repository Layout

```
xiona/
├── apps/web/                  # React 18 + TS + Vite + Glisse 1.0.2 SPA (SVG icons, aurora backdrops, PWA, no CDNs)
├── configs/                   # profiles.yaml, languages.yaml, model_catalog.json (SHA-256 pinned)
├── docs/
│   ├── ARCHITECTURE.md        # Request lifecycle, contracts, event bus, data layout
│   ├── API.md                 # Full REST + SSE reference & error codes
│   ├── INSTALL_FA.md          # راهنمای فارسی نصب لوکال / LAN / VPS (systemd + Nginx/Caddy) و هاست اشتراکی
│   ├── TESTING.md             # Test map & E2E browser verification guide (46 pytest, 19 UI, 14 responsive)
│   ├── UI_BRANDING.md         # Logo palette, Glisse tokens & RTL rules, WCAG contrast, breakpoints & assets
│   ├── BENCHMARK_RESULTS.md   # Latest measured benchmark report
│   ├── benchmark_results.json # Machine-readable benchmark metrics
│   ├── brand/                 # Official XIONA logo & derived emblem/lockup assets
│   ├── components/            # One document per each of the 13 components
│   └── screenshots/           # 21 real captured UI screenshots (desktop + mobile, LTR + RTL, dark + light)
├── scripts/windows_quickstart.ps1 # Windows PS 5.1+ bootstrap (per-user CPython, NumPy/FAISS/llama native preflight, npm.cmd build)
├── scripts/windows_build_llama_noavx.ps1 # Build non-AVX/SSE4.2 llama-cpp wheel with MSVC for pre-x86-64-v2 CPUs (e.g. Core2)
├── scripts/windows_start.ps1  # Repeat-launch helper for an installed Windows .venv + built Web UI
├── scripts/e2e_glisse.py      # Shared Glisse token/backdrop/SVG, settled-lens, slider-axis & RAM-fit probes
├── scripts/verify_ui.py       # Playwright functional end-to-end verification (19 checks + clean network lists)
├── scripts/verify_responsive.py # Playwright responsive/Glisse/theme/brand/RTL verification (14 check groups)
├── scripts/build_brand_assets.py # Offline logo → favicon / PWA / emblem / aurora-{dark,light}.webp generator
├── src/xiona/                 # 13 modular engines + FastAPI server + CLI + benchmarks
├── tests/                     # 46 pytest unit & integration tests
└── pyproject.toml             # Optional extras per capability ([vectors], [nn], [onnx], [image], [stt], …)
```

## 10. Known Limitations & Honest Roadmap

- **No released family checkpoint yet:** the Xio/Xode pilots are pipeline-validation paths, not production foundation models. Xio v1.0 and Xode v1.0 remain roadmap targets; no release is claimed.
- **Independent training only:** XIONA families start from random initialization and cannot use an external base model or weights from another family. Checkpoints are product-loadable only after their provenance manifest and assets pass verification.
- **Lexical vs neural retrieval:** default TF-IDF is fast, multilingual across scripts, and exact on overlapping terminology, but cross-lingual paraphrase retrieval without shared tokens needs a local neural embedder (`sentence-transformers` + local `multilingual-e5-small` snapshot).
- **ONNX KV-cache:** ONNX v1 export recomputes prefill each decode step; the PyTorch backend uses incremental KV caching.
- **Next increments:** independent family architectures/training, release-gated versioning, external past-KV ONNX graph, and ANN (`IndexHNSW`) vector tier for >100k memories.
