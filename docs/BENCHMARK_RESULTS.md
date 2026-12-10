# XIONA Benchmark Results (Measured)

> **Historical/archived:** these measurements used third-party pretrained GGUF models before the current provenance policy. They do not describe models available in the current product; third-party models are no longer listed, loaded, or downloadable.

- **XIONA version:** 0.1.0
- **Timestamp (UTC):** 2026-12-07T02:24:44Z
- **CPU:** Intel(R) Xeon(R) Processor @ 2.60GHz — 1 physical / 2 logical cores (avx512_vnni)
- **RAM:** 1983 MB total (1482 MB available at probe)
- **Selected profile:** `low_end` (ctx=2048, threads=2)

## 1. Multilingual Detection
- Throughput: **2,153 texts/s**
- Tier-1 (12 languages, 36 native sentences): **accuracy = 1.0000**, **macro-F1 = 1.0000**

## 2. Persistent Memory & Vector Search
- Vector backend: `faiss.IndexIDMap2(IndexFlatIP)` (dim=4096)
- Multilingual TF-IDF embedding throughput: **1,459 texts/s**
- FAISS bulk add (1000 vectors): **10.01 ms**
- FAISS exact search k=5: **p50 = 0.5979 ms**, **p95 = 0.6443 ms**
- Full engine `remember()` (SQLite WAL + index persist): **p50 = 4.59 ms**, **p95 = 6.54 ms**
- Retrieval suite (8 multilingual queries): **Recall@3 = 1.0000**, **MRR@3 = 1.0000**, **nDCG@3 = 1.0000** (xiona-hashed-multilingual-tfidf-v1)

## 3. Local GGUF Inference (llama.cpp)
- Model: `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` (EXTERNAL_PRETRAINED, n_ctx=2048)

| Threads | Load (s) | RSS delta (MB) | TTFT (ms) | Decode tok/s | Prefill tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.420 | 585.8 | 294.6 | 15.29 | 134.08 |
| 2 | 0.315 | 580.5 | 292.2 | 25.50 | 132.82 |

- Alternating 4-run decode trials per thread count (`[15.69, 16.11, 15.08, 14.3]` vs `[26.63, 23.9, 26.5, 24.96]`): 2 threads is **1.67×** 1 thread.

## 4. XIONA-Native From-Scratch Transformer (Real Training)
- Provenance: `XIONA_FROM_SCRATCH` — **809,728 unique parameters**
- Held-out val loss: **6.3426 → 0.2098** (perplexity **568.29 → 1.23**)
- Training throughput: **7,717.0 tokens/s** (2.65s)
- Sample greedy generation after training: `Local AI runs models on your own device without cloud APIs.`
- PyTorch KV-cache 16-token decode: **0.025s**
- ONNX numerical max |diff| vs PyTorch: **5e-06**
- ONNX size FP32 → INT8: **3.741 MB → 1.305 MB**
- ONNX 16-step decode (no KV inputs): FP32 **0.018s** vs INT8 **0.015s**
- _Note: ONNX v1 graph recomputes prefill each step (no external KV-cache inputs yet); PyTorch & llama.cpp backends use KV-cache decoding._

## 5. Per-Model Multilingual Proficiency & RAM Gate

| Lang | Qwen2.5-0.5B pass / tok/s / output | Qwen2.5-1.5B pass / tok/s / output |
|:--|--|--|
| `en` | ✅ (18.6) `144` | ✅ (8.2) `144` |
| `fa` | ❌ (21.7) `ایرانیه` | ✅ (8.6) `تهران` |
| `ar` | ✅ (14.2) `باريس` | ✅ (6.5) `باريس` |
| `de` | ✅ (24.1) `Berlin` | ✅ (12.8) `Berlin` |
| `fr` | ✅ (14.2) `Tokyo` | ✅ (6.4) `Tokyo` |
| `es` | ✅ (12.4) `42` | ✅ (6.2) `42` |
| `zh` | ✅ (26.0) `北京` | ✅ (12.7) `北京` |

- **Qwen2.5-0.5B-Instruct-Q4_K_M** (fresh subprocess, n_ctx=1024): factual+script **6/7**, mean decode **18.75 tok/s**, RSS delta **580 MB** (process RSS **646 MB**).
- **Qwen2.5-1.5B-Instruct-Q4_K_M** (fresh subprocess, n_ctx=1024): factual+script **7/7**, mean decode **8.79 tok/s**, RSS delta **1411 MB** (process RSS **1477 MB**).

### Production RAM Gate Verdicts (Profile A on this host)
- `qwen2.5-0.5b-instruct-q4_k_m` (~600 MB est.): **✅ allowed** — fits within safe RAM budget
- `smollm2-135m-instruct-q8_0` (~180 MB est.): **✅ allowed** — fits within safe RAM budget
- `qwen2.5-1.5b-instruct-q4_k_m` (~1500 MB est.): **🚫 blocked** — Estimated 1500 MB exceeds safe RAM budget 895 MB (available=1444 MB). Choose a smaller model or stronger quantization.
- `llama-3.2-3b-instruct-q4_k_m` (~2200 MB est.): **🚫 blocked** — Estimated 2200 MB exceeds safe RAM budget 895 MB (available=1444 MB). Choose a smaller model or stronger quantization.
