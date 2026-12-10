# Testing, Benchmarking & End-to-End Verification

XIONA treats tests and benchmarks as proof of functionality: no test mocks learning metrics, and no benchmark uses hardcoded numbers.

## 1. Automated Test Suite (`pytest`)

```bash
source .venv/bin/activate
python -m pytest            # 46 tests, ~9.0 s on 2 vCPUs
python -m pytest -v tests/test_tokenizer_and_nn.py
```

> **RAM note:** `tests/test_api.py::test_real_gguf_inference_and_ram_gate` loads the real 491 MB Qwen2.5-0.5B GGUF. Stop a running `xiona serve` process (or let its model stay unloaded) before running the suite on a 2 GB host so the live RAM gate has full headroom. If `~/.cache/xiona/models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` is absent, that single test is skipped explicitly.

### Test Map (46 tests)

| File | Tests | What it proves |
|---|---:|---|
| `tests/test_hardware.py` | 5 | Real hardware probe consistency; synthetic low/standard/high profile selection (incl. 64 GB RAM without GPU/cores → Standard); memory-pressure context degradation (`warn`→2048, `critical`→1024); forced override; quantization ranking & allocation gate |
| `tests/test_multilingual.py` | 8 | 36-sentence Tier-1 suite (acc=1.0, macro-F1=1.0); fa/ar/ur disambiguation; ja/ko/zh/uk/ru disambiguation; RTL by code & native text; ISO normalization (`fa-IR`, `zh-Hans`, `DE_at`) & validity; low-confidence uninformative ASCII; honest translation unavailability; native response directives |
| `tests/test_memory.py` | 9 | Pending/rejected exclusion from retrieval; Fernet ciphertext at rest (DB, WAL, index) + `0600` key; dedup & update re-embedding; deletion + restart persistence + lost-index reconciliation; FAISS vs NumPy exact ranking parity; session short-term window & TextRank compaction; explicit vs implicit memory extraction; fa/ar/de explicit & implicit extraction (`که`/`أن`/`dass` stripping without breaking `أنني`); empty/oversized rejection |
| `tests/test_security.py` | 3 | `PathGuard` blocks `..` traversal, symlink escape, and `/etc/passwd`; Luhn-aware PII redaction (redacts valid card, preserves invalid 16-digit order ID); Fernet round-trip + tamper detection |
| `tests/test_learning.py` | 6 | Refuses unapproved dataset builds; SHA-256 versioning, idempotent rebuild, PII redaction counts, revocation; feedback → SFT + DPO `chosen`/`rejected`; document ingest → pending (invisible) → verify (retrievable) → dedup → delete; HTML `<script>` stripping & chunk bounds; rank-1 verified no-retrain knowledge update |
| `tests/test_tokenizer_and_nn.py` | 5 | Lossless ByteLevel BPE round-trip incl. unseen emoji/math/CJK/Arabic; random-init loss ≈ `ln(V)` & finite gradients; LoRA freezes base, changes logits, and merges with `<1e-5` max diff across save/reload; 60-step from-scratch training reduces held-out loss, generates target tokens, exports ONNX (`<1e-4` diff) + INT8 runs in ORT; corrupted/missing safetensors raise `ValueError` |
| `tests/test_api.py` | 10 | Honest capability status without model; `/chat` returns **503** `no_model_available` (never fakes); memory command via SSE without LLM (asserts single session, 2 messages, `meta.session_id == done.session_id` — no ghost session); bearer auth 401/200; `PathGuard` 403 & both download gates (strict network + missing consent) 403; multimodal honest 503 + image upload validation 200/422; full API cycle (approved knowledge → dataset → from-scratch job → promotion gate → `XIONA_FROM_SCRATCH` load & chat → ONNX+INT8 export → LoRA fine-tune inheriting base arch → `XIONA_FINE_TUNED` promotion with `base_model` link → load & chat); single-sample dataset never leaks train into val (`val_is_holdout=False`, refuses auto-promote); mid-stream `aclose()` persists partial turn with `finish_reason="cancelled"`; real GGUF `17*6 → 102` + unload |

---

## 2. Browser End-to-End Verification (`scripts/verify_ui.py`)

Drives the actual built SPA in headless Chromium against a live server via Playwright:

```bash
# Terminal 1
xiona serve --host 0.0.0.0 --port 8420

# Terminal 2
pip install playwright
playwright install chromium-headless-shell
python scripts/verify_ui.py --base-url http://127.0.0.1:8420 --out docs/screenshots
```

**Minimal Debian containers without system GUI libraries:** download and extract the shared libraries into user space (no root required):
```bash
mkdir -p /tmp/pwdebs /tmp/pwlibs && cd /tmp/pwdebs
apt-get download libnspr4 libnss3 libatk1.0-0t64 libatk-bridge2.0-0t64 \
  libxdamage1 libxkbcommon0 libasound2t64 libatspi2.0-0t64
for f in *.deb; do dpkg-deb -x "$f" /tmp/pwlibs; done
LD_LIBRARY_PATH=/tmp/pwlibs/usr/lib/x86_64-linux-gnu python scripts/verify_ui.py
```

Both suites close Chromium via `contextlib.closing` even on assertion failure so a crashed run never leaks renderer RAM. Shared Glisse helpers (`scripts/e2e_glisse.py`) check public `--lg-*` tokens, the same-origin `aurora-{dark,light}.webp` backdrop and `#meta-theme-color`, named `svg[data-xi]` icon hygiene, **settled** lens alignment (`wait_selection_rest`: two consecutive samples within 2px center / 1.5px width, reading `--lg-tab-inset` / `data-lifted` from the inner `.lg-tab-bar` / `.lg-segmented`), LTR slider fill/thumb consistency, and model-load headroom.

> **1.9 GiB host note (`verify_ui.py`):** Profile A allows `min(available − 192 MB, available × 0.62)`, so loading the 600 MB 0.5B GGUF requires **≥ 968 MB available**. `verify_ui.py` launches Chromium with `--single-process --no-zygote --disable-dev-shm-usage` (~45–80 MB lower PSS) and collects V8 garbage / recycles the page after unload. When headroom allows, clicking **Load** on 0.5B activates it directly (`reload_0p5b_via_ui`). If the open test browser itself keeps the host below 968 MB, the test instead requires the honest **507** banner and `no model loaded` state (`reload_0p5b_host_ram_gate_honest`), closes Chromium, restores 0.5B through the same load API, and runs steps 13–19 in a fresh browser. The 1.5B 507 check is always strict; `verify_responsive.py` runs under standard multi-process Chromium.

### Verified UI flows (19 checks + 3 clean lists)
1. Brand lockup renders (`xiona` + `AI`) and `/brand/xiona-mark-96.png` loads with `naturalWidth > 0`.
2. Check that only verified XIONA family checkpoints appear in the model inventory; external catalog/download paths must be rejected.
3. Public Glisse tokens (`--lg-fill = #9c4900`), `aurora-dark.webp` backdrop, `#meta-theme-color`, and ≥ 18 named `svg[data-xi]` icons with no legacy Unicode glyph buttons.
4. Generation & learning `dialog.lg-dialog[open]`: preset `SegmentedControl` (3 radios), temperature `Slider` (`Home` → `0.00`), max-tokens `Stepper` (`256 → 240 → 256` via `Decrease`/`Increase`), `Approve this turn for learning` `Switch`, and live `.gen-readout`.
5. English SSE turn at `temp=0` (`17 * 6` → `102`) with `External pretrained` badge (`title` asserts `NOT trained by XIONA`).
6. Explicit remember command → deterministic confirmation + `Memory engine` badge.
7. Implicit preference → pending candidate banner rendered in chat.
8. Inline user approval promotes the candidate into approved personal memory.
9. Mid-stream **Stop** button → cooperative cancel, composer cleared, partial turn persisted.
10. Memory panel lists approved personal facts; 4-way status `SegmentedControl` thumb settles aligned on every stop.
11. Unload 0.5B → attempt 1.5B load → honest **507** `exceeds safe RAM budget` error banner.
12. Reload 0.5B via the Models panel **or**, only when the live host gate reports insufficient headroom under the open browser, honest 507 + unloaded UI followed by browser-free API restore (exactly one of `reload_0p5b_via_ui` / `reload_0p5b_host_ram_gate_honest`).
13. Learning panel fast evals → `100.0%` rendered in **exactly 4** `.stat-card.inset`, honest `Not run` LLM QA card.
14. LoRA mode → base-checkpoint selector + `rank` (`8 → 9`) / `alpha` `Stepper` groups render, `vocab` hidden, and `.lr-field` is the **only** `input[type=number]`; `from_scratch` restores `vocab`.
15. System panel renders the honest capability matrix (4 inset hardware `StatCard`s) with unavailable items marked off.
16. System panel img2img/inpainting: upload 1×1 PNG base + mask → second `FileField` + strength `Slider` (fill/thumb consistent) + `Inpaint image` enabled → clicking surfaces honest **503** `unavailable` (no diffusion weights installed).
17. Switch UI language to Persian → `<html dir="rtl">`.
18. Persian remember command → native RTL confirmation without leading `که`.
19. Glisse `ConfirmDialog`: hover-reveal delete → valid description markup (no nested `<p>`) → **انصراف** keeps the session → destructive confirm deletes it (no `window.confirm`).

All three diagnostic lists must also be empty: `unexpected_console_errors` (intentional 507/503 resource logs filtered), `failed_requests` (intentional SSE abort excluded), and `zero_external_network_requests`.

Expected final output: `ALL_UI_CHECKS_OK (19 passed)`.

### Responsive, Glisse, Gold-Theme, Brand & RTL Verification (`scripts/verify_responsive.py`)

```bash
LD_LIBRARY_PATH=/tmp/pwlibs/usr/lib/x86_64-linux-gnu python scripts/verify_responsive.py \
  --base-url http://127.0.0.1:8420 --out docs/screenshots
```

Covers **14 check groups** across `1440×900`, `1024×768`, `834×1112`, `390×844`, `360×800` (Persian & Arabic), `844×390` landscape, and `320×640` in dark + light themes. Every overflow check also asserts `.models-table-wrap` has `scrollWidth <= clientWidth + 1` (≤ 1340px labeled cards, ≥ 1341px table):
1. All favicon / touch / PWA / emblem / aurora assets & `manifest.webmanifest` return HTTP 200 with non-empty bodies and valid content types.
2. Desktop dark: all 5 panels overflow-free; `--accent = #fccd07`, `--lg-fill = #9c4900`, `aurora-dark.webp`, `#meta-theme-color = #14110a`.
3. Desktop light: `data-theme="light"`, `#meta-theme-color = #faf6ec`, `--accent = #f7c600`, `--lg-fill = #9b3d01`, `aurora-light.webp`; all panels overflow-free.
4. Compact laptop `1024×768`: persistent rail + all panels (incl. model cards) overflow-free and unclipped.
5. Tablet `834×1112`: off-canvas drawer opens/closes per section, moves focus to Close on open, closes on `Escape` (restoring focus to Menu) and on backdrop click.
6. Phone `390×844` dark: bottom 5-slot `LiquidTabBar` switches all sections with the settled lens under each selected tab; single-row toolbar (≤ 42px), 16px composer, composer clear of the tab bar.
7. Phone Glisse generation `dialog.lg-sheet[open]`: content-fitted height (< 72% of 844px), aligned 3-preset thumb, consistent slider axis, visible `.stepper-output`.
8. Phone light theme: all 5 panels overflow-free; labeled model cards keep actions reachable; System file pickers stay in bounds when scrolled.
9. Ghost-session regression: after the streamed memory turn, `/sessions` contains exactly **one** matching session with `message_count == 2`.
10. Small phone `360×800` Persian RTL: all panels overflow-free, native RTL confirmation, drawer docks to the **right** edge, light-theme toggle inside the drawer.
11. Small phone `360×800` Arabic RTL: all panels overflow-free, native RTL turn & drawer docking.
12. RTL Glisse geometry (FA & AR): reversed right-to-left `TabBar` and preset/status `SegmentedControl` labels with settled LTR lens math, LTR slider fill/thumb consistency, mirrored `Select` chevron on the inline-end side.
13. Short landscape `844×390` overflow-free across sections.
14. Tiny `320×640` overflow-free across sections: icon-only Send (`data-icon="only"` + `aria-label`), 16px composer, `.messages-scroll` at `scrollTop = 0`, entire empty hero between toolbar and composer; **zero unexpected console/page errors** and **zero external network requests** overall.

Expected final output: `ALL_RESPONSIVE_CHECKS_OK (14 passed)`. See [`UI_BRANDING.md`](UI_BRANDING.md) for Glisse architecture, palette contrast ratios, and breakpoint behavior.

---

## 3. Benchmark Reproduction

```bash
xiona benchmark
# Optional flags: --no-gguf, --no-nn, --out PATH, --markdown PATH
```

Methodology notes:
- **GGUF thread scaling:** runs 2 alternating rounds (`1,2` then `2,1`) × 2 prompts × 48 generated tokens, so CPU warmup, turbo state, and OS page-cache ordering cannot favor either thread count. Prefill time is captured with a `logits_processor` hook fired immediately after prefill; decode tok/s excludes the first token.
- **Per-model multilingual comparison:** each GGUF runs in a **fresh isolated subprocess** at identical `n_ctx=1024`, `n_threads=2`, `temp=0` so prior imports (e.g. PyTorch) and allocator fragmentation cannot skew RSS. Both factual keyword match and native-script compliance must hold for a language case to pass.
- **From-scratch NN benchmark:** trains on a fixed multilingual ChatML corpus with deterministic seed, evaluates held-out loss/perplexity before step 0 and after training, verifies ONNX logits against PyTorch, and measures FP32 vs INT8 ORT latency on the same inputs.
