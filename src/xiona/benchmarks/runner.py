"""End-to-end real benchmark suite for XIONA. Writes JSON + Markdown reports (no synthetic numbers)."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from xiona import __version__
from xiona.contracts import ChatMessage, GenerationParams, MemoryKind, MemoryStatus, Role
from xiona.core.config import XionaSettings
from xiona.hardware import HardwareOptimizationEngine, detect_hardware
from xiona.inference import LlamaCppBackend
from xiona.learning.evals import (
    TIER1_DETECTION_SUITE,
    evaluate_language_detection,
    evaluate_memory_retrieval,
)
from xiona.memory import LongTermMemoryEngine
from xiona.memory.embeddings import HashedMultilingualTfidfEmbedder
from xiona.multilingual import MultilingualProcessingEngine


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "mean": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
    }


def benchmark_memory(settings: XionaSettings, n_vectors: int = 1000) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="xiona_bench_") as tmp:
        s = replace(settings, data_dir=Path(tmp), encrypt_personal_memory=False)
        emb = HashedMultilingualTfidfEmbedder()
        mem = LongTermMemoryEngine(s, embedder=emb)
        corpus = [
            f"Technical note {i}: component {i % 13} uses quantized weights and local cache shard {i % 7} "
            f"for retrieval pipeline benchmark topic_{i % 40}."
            for i in range(n_vectors)
        ]
        # Raw batch embed throughput
        t0 = time.perf_counter()
        vecs = emb.embed(corpus)
        embed_s = time.perf_counter() - t0

        # Full engine remember() latency (SQLite WAL + FAISS snapshot)
        write_ms: list[float] = []
        ids: list[str] = []
        # Subsample full-engine writes to 200 so fsync cost doesn't dominate CI, batch-fill rest.
        for i, text in enumerate(corpus[:200]):
            t1 = time.perf_counter()
            ids.append(mem.remember(text, MemoryKind.SEMANTIC, MemoryStatus.APPROVED, language="en"))
            write_ms.append((time.perf_counter() - t1) * 1000.0)

        # Bulk FAISS add + search latency at n_vectors scale
        emb.observe_documents(corpus[200:])
        all_vecs = emb.embed(corpus)
        from xiona.memory.vector_store import FaissVectorIndex

        idx = FaissVectorIndex(emb.dimension)
        int_ids = list(range(1, n_vectors + 1))
        t2 = time.perf_counter()
        idx.add(int_ids, all_vecs)
        bulk_add_ms = (time.perf_counter() - t2) * 1000.0

        q_lat_ms: list[float] = []
        for i in range(200):
            q = all_vecs[(i * 7) % n_vectors]
            t3 = time.perf_counter()
            hits = idx.search(q, k=5)
            q_lat_ms.append((time.perf_counter() - t3) * 1000.0)
            assert hits[0][0] == ((i * 7) % n_vectors) + 1

        t4 = time.perf_counter()
        removed = idx.remove(list(range(1, 101)))
        delete_ms = (time.perf_counter() - t4) * 1000.0

        return {
            "n_vectors": n_vectors,
            "dimension": emb.dimension,
            "vector_backend": idx.backend,
            "embed_texts_per_second": round(n_vectors / max(embed_s, 1e-6), 1),
            "bulk_faiss_add_ms": round(bulk_add_ms, 3),
            "faiss_query_k5_ms": _percentiles(q_lat_ms),
            "faiss_delete_100_ms": round(delete_ms, 3),
            "deleted_count": removed,
            "full_engine_remember_ms": _percentiles(write_ms),
        }


def benchmark_detection(settings: XionaSettings) -> dict[str, Any]:
    ml = MultilingualProcessingEngine(settings)
    texts = [t for samples in TIER1_DETECTION_SUITE.values() for t in samples] * 50
    t0 = time.perf_counter()
    for t in texts:
        ml.detect(t)
    elapsed = time.perf_counter() - t0
    quality = evaluate_language_detection(ml)
    return {
        "texts_per_second": round(len(texts) / max(elapsed, 1e-6), 1),
        "tier1_accuracy": quality["accuracy"],
        "tier1_macro_f1": quality["macro_f1"],
        "per_language_f1": {k: v["f1"] for k, v in quality["per_language"].items()},
    }


def benchmark_gguf(model_path: Path, n_ctx: int = 2048) -> dict[str, Any]:
    import psutil

    proc = psutil.Process()
    results: dict[str, Any] = {"model_file": model_path.name, "n_ctx": n_ctx, "threads": {}}
    prompts = [
        "Explain in two sentences why local AI inference improves user privacy.",
        "What is 128 multiplied by 24? Show the final number clearly.",
    ]
    thread_counts = (1, 2)
    agg: dict[int, dict[str, Any]] = {
        t: {"load": [], "rss": [], "decode": [], "prefill": [], "ttft": [], "samples": []}
        for t in thread_counts
    }
    # 2 alternating rounds (1,2 then 2,1) so CPU warmup / turbo / page-cache order cannot bias either.
    for round_idx in range(2):
        order = thread_counts if round_idx % 2 == 0 else tuple(reversed(thread_counts))
        for threads in order:
            rss_before = proc.memory_info().rss / (1024 * 1024)
            backend = LlamaCppBackend()
            info = backend.load(str(model_path), n_ctx=n_ctx, n_threads=threads, n_batch=128)
            rss_loaded = proc.memory_info().rss / (1024 * 1024)
            agg[threads]["load"].append(info["load_seconds"])
            agg[threads]["rss"].append(rss_loaded - rss_before)
            for p in prompts:
                msgs = [
                    ChatMessage(role=Role.SYSTEM, content="You are XIONA. Be concise."),
                    ChatMessage(role=Role.USER, content=p),
                ]
                r = backend.generate_messages(msgs, GenerationParams(max_tokens=48, temperature=0.0))
                agg[threads]["decode"].append(r.usage.tokens_per_second)
                agg[threads]["ttft"].append(r.usage.time_to_first_token_seconds * 1000.0)
                if r.usage.prefill_tokens_per_second > 0:
                    agg[threads]["prefill"].append(r.usage.prefill_tokens_per_second)
                if round_idx == 0:
                    agg[threads]["samples"].append(r.text.strip())
            backend.unload()
    for t in thread_counts:
        row = agg[t]
        results["threads"][str(t)] = {
            "load_seconds": round(statistics.mean(row["load"]), 3),
            "rss_delta_mb": round(statistics.mean(row["rss"]), 1),
            "ttft_ms_mean": round(statistics.mean(row["ttft"]), 1),
            "decode_tokens_per_second_mean": round(statistics.mean(row["decode"]), 2),
            "decode_runs": [round(x, 2) for x in row["decode"]],
            "prefill_tokens_per_second_mean": round(statistics.mean(row["prefill"]), 2)
            if row["prefill"]
            else None,
            "sample_outputs": row["samples"],
        }
    if results["threads"]["1"]["decode_tokens_per_second_mean"] > 0:
        ratio = (
            results["threads"]["2"]["decode_tokens_per_second_mean"]
            / results["threads"]["1"]["decode_tokens_per_second_mean"]
        )
        results["threads_2_vs_1_speedup"] = round(ratio, 3)
    return results


def benchmark_native_nn(steps: int = 80) -> dict[str, Any]:
    """Real from-scratch training + ONNX/INT8 export benchmark on a small multilingual corpus."""
    import torch
    from xiona.nn import (
        TrainingConfig,
        XionaTokenizer,
        XionaTransformer,
        export_to_onnx,
        quantize_onnx_int8,
        train_xiona_model,
    )

    base_pairs = [
        ("Hello, who are you?", "I am XIONA, a local AI system."),
        ("What is local AI?", "Local AI runs models on your own device without cloud APIs."),
        ("سلام، تو کی هستی؟", "من زینا هستم، یک هوش مصنوعی محلی."),
        ("حافظه چیست؟", "حافظه اطلاعات تأییدشده را بین جلسات نگه می‌دارد."),
        ("Was ist XIONA?", "XIONA ist ein lokales und unabhaengiges KI-System."),
        ("Was ist Speicher?", "Der Speicher bewahrt freigegebene Fakten zwischen Sitzungen."),
        ("مرحبا، ما هو زينا؟", "زينا نظام ذكاء اصطناعي محلي مستقل."),
        ("Bonjour, qui es-tu ?", "Je suis XIONA, un systeme d'IA local."),
    ]
    from xiona.language.templates import format_prompt

    rendered = [
        format_prompt([ChatMessage(role=Role.USER, content=u)], "xiona_chatml") + a + "<|im_end|>"
        for (u, a) in base_pairs
    ]
    corpus = rendered * 16
    with tempfile.TemporaryDirectory(prefix="xiona_nn_bench_") as tmp:
        tmp_p = Path(tmp)
        tok, tok_stats = XionaTokenizer.train(corpus, vocab_size=1024, min_frequency=1, output_dir=tmp_p / "tok")
        cfg = TrainingConfig(
            steps=steps, batch_size=4, seq_len=64, learning_rate=2e-3, warmup_steps=8,
            eval_interval=max(10, steps // 4), eval_batches=4, threads=1,
            model_arch={
                "d_model": 128, "n_layers": 4, "n_heads": 4, "n_kv_heads": 2,
                "d_ff": 352, "max_seq_len": 128, "tie_embeddings": True,
            },
        )
        summary = train_xiona_model(corpus[:112], corpus[112:], tok, cfg, tmp_p / "run")
        export_dir = Path(summary["export_dir"])
        onnx_info = export_to_onnx(export_dir)
        int8_info = quantize_onnx_int8(Path(onnx_info["onnx_path"]))

        # Inference latency: PyTorch KV-cache vs ONNX FP32 vs ONNX INT8
        model = XionaTransformer.load_checkpoint(export_dir)
        prompt_ids = torch.tensor([[tok.bos_id] + tok.encode("<|im_start|>user\nHello, who are you?<|im_end|>\n<|im_start|>assistant\n")])
        t0 = time.perf_counter()
        torch_gen = list(model.generate(prompt_ids, max_new_tokens=16, temperature=0.0))
        torch_s = time.perf_counter() - t0

        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        lat: dict[str, float] = {}
        for label, path in (("fp32", Path(onnx_info["onnx_path"])), ("int8", Path(int8_info["int8_onnx_path"]))):
            sess = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
            ids = prompt_ids.numpy()
            t1 = time.perf_counter()
            for _ in range(16):
                logits = sess.run(["logits"], {"input_ids": ids})[0]
                nxt = int(np.argmax(logits[0, -1]))
                if nxt == tok.eos_id:
                    break
                ids = np.concatenate([ids, np.array([[nxt]], dtype=np.int64)], axis=1)
            lat[label] = time.perf_counter() - t1

        return {
            "provenance": summary["provenance"],
            "unique_parameters": summary["parameters"],
            "tokenizer": tok_stats.model_dump(),
            "val_loss_before": summary["metrics_before"]["val_loss"],
            "val_loss_after": summary["metrics_after"]["val_loss"],
            "val_perplexity_before": summary["metrics_before"]["val_perplexity"],
            "val_perplexity_after": summary["metrics_after"]["val_perplexity"],
            "training_seconds": summary["training_seconds"],
            "train_tokens_per_second": summary["avg_tokens_per_second"],
            "pytorch_kv_cache_16tok_seconds": round(torch_s, 4),
            "pytorch_generated_text": tok.decode(torch_gen),
            "onnx_export_max_abs_diff": onnx_info["numerical_max_abs_diff_vs_torch"],
            "onnx_fp32_mb": onnx_info["size_mb"],
            "onnx_int8_mb": round(int8_info["quantized_bytes"] / (1024 * 1024), 3),
            "onnx_fp32_16step_seconds": round(lat["fp32"], 4),
            "onnx_int8_16step_seconds": round(lat["int8"], 4),
            "note": "ONNX v1 graph recomputes prefill each step (no external KV-cache inputs yet); "
            "PyTorch & llama.cpp backends use KV-cache decoding.",
        }


MULTILINGUAL_CASES: list[dict[str, Any]] = [
    {
        "lang": "en",
        "prompt": "What is 24 multiplied by 6? Reply with only the number.",
        "system": "Answer concisely in English. Output only the number.",
        "any_of": ["144"],
    },
    {
        "lang": "fa",
        "prompt": "پایتخت ایران کجاست؟ فقط نام شهر را بنویسید.",
        "system": "پاسخ را فقط به زبان فارسی و به صورت نام شهر بده.",
        "any_of": ["تهران", "طهران"],
        "script": "arabic",
    },
    {
        "lang": "ar",
        "prompt": "ما عاصمة فرنسا؟ أجب باسم المدينة فقط.",
        "system": "أجب باللغة العربية باسم المدينة فقط.",
        "any_of": ["باريس"],
        "script": "arabic",
    },
    {
        "lang": "de",
        "prompt": "Was ist die Hauptstadt von Deutschland? Antworte nur mit dem Stadtnamen.",
        "system": "Antworte knapp auf Deutsch, nur mit dem Stadtnamen.",
        "any_of": ["berlin"],
    },
    {
        "lang": "fr",
        "prompt": "Quelle est la capitale du Japon ? Réponds uniquement par le nom de la ville.",
        "system": "Réponds brièvement en français, uniquement par le nom de la ville.",
        "any_of": ["tokyo", "tōkyō"],
    },
    {
        "lang": "es",
        "prompt": "¿Cuánto es 15 más 27? Responde solo con el número.",
        "system": "Responde brevemente en español, solo con el número.",
        "any_of": ["42"],
    },
    {
        "lang": "zh",
        "prompt": "中国的首都是哪里？只回答城市名称。",
        "system": "请用中文简短回答，只写城市名称。",
        "any_of": ["北京"],
        "script": "cjk",
    },
]


def _run_multilingual_cases(model_path: str, n_ctx: int, n_threads: int) -> dict[str, Any]:
    import psutil

    proc = psutil.Process()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    backend = LlamaCppBackend()
    info = backend.load(model_path, n_ctx=n_ctx, n_threads=n_threads, n_batch=128)
    rss = proc.memory_info().rss / (1024 * 1024)
    rows: list[dict[str, Any]] = []
    for case in MULTILINGUAL_CASES:
        msgs = [
            ChatMessage(role=Role.SYSTEM, content=case["system"]),
            ChatMessage(role=Role.USER, content=case["prompt"]),
        ]
        r = backend.generate_messages(msgs, GenerationParams(max_tokens=20, temperature=0.0))
        txt = r.text.strip()
        low = txt.lower()
        factual_hit = any(k.lower() in low for k in case["any_of"])
        script_ok = True
        if case.get("script") == "arabic":
            arabic_chars = sum(1 for c in txt if "\u0600" <= c <= "\u06ff")
            script_ok = arabic_chars >= 2 and arabic_chars / max(1, sum(1 for c in txt if c.isalpha())) >= 0.5
        elif case.get("script") == "cjk":
            cjk_chars = sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")
            script_ok = cjk_chars >= 2
        rows.append(
            {
                "lang": case["lang"],
                "factual_hit": factual_hit,
                "native_script_ok": script_ok,
                "passed": factual_hit and script_ok,
                "decode_tok_s": r.usage.tokens_per_second,
                "output": txt.replace("\n", " ")[:160],
            }
        )
    result = {
        "rss_mb": round(rss, 1),
        "rss_delta_mb": round(rss - rss_before, 1),
        "n_ctx": info.get("n_ctx", n_ctx),
        "passed": sum(1 for x in rows if x["passed"]),
        "total": len(rows),
        "mean_decode_tok_s": round(statistics.mean(x["decode_tok_s"] for x in rows), 2),
        "cases": rows,
    }
    backend.unload()
    return result


def benchmark_multilingual_models(settings: XionaSettings) -> dict[str, Any]:
    """Compare installed external GGUF sizes per language, plus verify the production RAM gate."""
    import json
    import subprocess
    import sys

    out: dict[str, Any] = {"cases_language_count": len(MULTILINGUAL_CASES), "models": {}}
    catalog = json.loads((settings.project_root / "configs" / "model_catalog.json").read_text("utf-8"))
    entries = catalog["models"] if isinstance(catalog, dict) and "models" in catalog else catalog
    installed_small = sorted(settings.models_dir.glob("*0.5B*Q4_K_M*.gguf"))
    installed_1p5 = sorted(settings.models_dir.glob("*1.5B*Q4_K_M*.gguf"))

    # Verify production RAM gate verdicts via the same HardwareOptimizationEngine.can_allocate
    # call used inside ModelManagementSystem.load_model().
    hw = HardwareOptimizationEngine(settings)
    hw.refresh()
    gates: dict[str, Any] = {}
    for entry in entries:
        if entry.get("backend") != "llama_cpp":
            continue
        ok, reason = hw.can_allocate(float(entry["approx_ram_mb"]))
        gates[entry["id"]] = {
            "approx_ram_mb": entry["approx_ram_mb"],
            "allowed_under_active_profile": ok,
            "reason": "fits within safe RAM budget" if ok else reason,
        }
    out["ram_gate"] = gates

    # Both models run in isolated, fresh subprocesses at identical n_ctx=1024 so prior parent-process
    # imports (e.g. PyTorch) cannot skew RSS comparisons, and unloading cannot fragment parent arenas.
    code = (
        "import json,sys; from xiona.benchmarks.runner import _run_multilingual_cases; "
        "print(json.dumps(_run_multilingual_cases(sys.argv[1], 1024, 2)))"
    )
    for label, paths in (
        ("Qwen2.5-0.5B-Instruct-Q4_K_M", installed_small),
        ("Qwen2.5-1.5B-Instruct-Q4_K_M", installed_1p5),
    ):
        if not paths:
            continue
        proc = subprocess.run(
            [sys.executable, "-c", code, str(paths[0])],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode == 0:
            out["models"][label] = json.loads(proc.stdout.strip().splitlines()[-1])
            if "1.5B" in label:
                out["models"][label]["note"] = (
                    "Measured directly in an isolated subprocess at n_ctx=1024; production ModelManagementSystem "
                    "blocks this model under Profile A because estimated RAM exceeds the safe budget."
                )
        else:
            out["models"][label] = {"error": proc.stderr[-400:]}
    return out


def run_all(
    settings: XionaSettings,
    include_gguf: bool = True,
    include_nn: bool = True,
    include_multilingual_models: bool = True,
) -> dict[str, Any]:
    hw_engine = HardwareOptimizationEngine(settings)
    report: dict[str, Any] = {
        "xiona_version": __version__,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": detect_hardware().model_dump(mode="json"),
        "profile": hw_engine.active_profile.model_dump(mode="json"),
        "language_detection": benchmark_detection(settings),
        "memory": benchmark_memory(settings),
        "retrieval_quality": evaluate_memory_retrieval(settings),
    }
    if include_gguf:
        ggufs = sorted(settings.models_dir.glob("*0.5B*Q4_K_M*.gguf")) or sorted(settings.models_dir.glob("*.gguf"))
        # Pick smallest installed GGUF to stay inside RAM budget.
        if ggufs:
            chosen = min(ggufs, key=lambda p: p.stat().st_size)
            report["gguf_inference"] = benchmark_gguf(chosen, n_ctx=hw_engine.active_profile.effective_n_ctx)
        else:
            report["gguf_inference"] = {"skipped": True, "reason": "No local GGUF model installed."}
    if include_gguf and include_multilingual_models:
        report["multilingual_model_comparison"] = benchmark_multilingual_models(settings)
    if include_nn:
        report["xiona_native_nn"] = benchmark_native_nn()
    return report


def to_markdown(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    mem = report["memory"]
    det = report["language_detection"]
    ret = report["retrieval_quality"]
    lines = [
        "# XIONA Benchmark Results (Measured)",
        "",
        f"- **XIONA version:** {report['xiona_version']}",
        f"- **Timestamp (UTC):** {report['timestamp']}",
        f"- **CPU:** {hw['cpu']['brand']} — {hw['cpu']['physical_cores']} physical / {hw['cpu']['logical_cores']} logical cores ({hw['cpu']['simd_level']})",
        f"- **RAM:** {hw['memory']['total_mb']:.0f} MB total ({hw['memory']['available_mb']:.0f} MB available at probe)",
        f"- **Selected profile:** `{report['profile']['spec']['name']}` (ctx={report['profile']['effective_n_ctx']}, threads={report['profile']['effective_threads']})",
        "",
        "## 1. Multilingual Detection",
        f"- Throughput: **{det['texts_per_second']:,.0f} texts/s**",
        f"- Tier-1 (12 languages, 36 native sentences): **accuracy = {det['tier1_accuracy']:.4f}**, **macro-F1 = {det['tier1_macro_f1']:.4f}**",
        "",
        "## 2. Persistent Memory & Vector Search",
        f"- Vector backend: `{mem['vector_backend']}` (dim={mem['dimension']})",
        f"- Multilingual TF-IDF embedding throughput: **{mem['embed_texts_per_second']:,.0f} texts/s**",
        f"- FAISS bulk add ({mem['n_vectors']} vectors): **{mem['bulk_faiss_add_ms']:.2f} ms**",
        f"- FAISS exact search k=5: **p50 = {mem['faiss_query_k5_ms']['p50']:.4f} ms**, **p95 = {mem['faiss_query_k5_ms']['p95']:.4f} ms**",
        f"- Full engine `remember()` (SQLite WAL + index persist): **p50 = {mem['full_engine_remember_ms']['p50']:.2f} ms**, **p95 = {mem['full_engine_remember_ms']['p95']:.2f} ms**",
        f"- Retrieval suite (8 multilingual queries): **Recall@3 = {ret['recall_at_3']:.4f}**, **MRR@3 = {ret['mrr_at_3']:.4f}**, **nDCG@3 = {ret['ndcg_at_3']:.4f}** ({ret['embedder']})",
        "",
    ]
    gguf = report.get("gguf_inference", {})
    lines.append("## 3. Local GGUF Inference (llama.cpp)")
    if gguf.get("skipped"):
        lines.append(f"- Skipped: {gguf['reason']}")
    else:
        lines.append(f"- Model: `{gguf['model_file']}` (EXTERNAL_PRETRAINED, n_ctx={gguf['n_ctx']})")
        lines.append("")
        lines.append("| Threads | Load (s) | RSS delta (MB) | TTFT (ms) | Decode tok/s | Prefill tok/s |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for t, row in gguf["threads"].items():
            lines.append(
                f"| {t} | {row['load_seconds']:.3f} | {row['rss_delta_mb']:.1f} | "
                f"{row['ttft_ms_mean']:.1f} | {row['decode_tokens_per_second_mean']:.2f} | "
                f"{row['prefill_tokens_per_second_mean']} |"
            )
        if "threads_2_vs_1_speedup" in gguf:
            lines.append("")
            lines.append(
                f"- Alternating 4-run decode trials per thread count (`{gguf['threads']['1']['decode_runs']}` vs "
                f"`{gguf['threads']['2']['decode_runs']}`): 2 threads is **{gguf['threads_2_vs_1_speedup']:.2f}×** 1 thread."
            )
    nn = report.get("xiona_native_nn")
    if nn:
        lines.extend([
            "",
            "## 4. XIONA-Native From-Scratch Transformer (Real Training)",
            f"- Provenance: `{nn['provenance']}` — **{nn['unique_parameters']:,} unique parameters**",
            f"- Held-out val loss: **{nn['val_loss_before']:.4f} → {nn['val_loss_after']:.4f}** "
            f"(perplexity **{nn['val_perplexity_before']:.2f} → {nn['val_perplexity_after']:.2f}**)",
            f"- Training throughput: **{nn['train_tokens_per_second']:,.1f} tokens/s** ({nn['training_seconds']:.2f}s)",
            f"- Sample greedy generation after training: `{nn['pytorch_generated_text']}`",
            f"- PyTorch KV-cache 16-token decode: **{nn['pytorch_kv_cache_16tok_seconds']:.3f}s**",
            f"- ONNX numerical max |diff| vs PyTorch: **{nn['onnx_export_max_abs_diff']}**",
            f"- ONNX size FP32 → INT8: **{nn['onnx_fp32_mb']:.3f} MB → {nn['onnx_int8_mb']:.3f} MB**",
            f"- ONNX 16-step decode (no KV inputs): FP32 **{nn['onnx_fp32_16step_seconds']:.3f}s** vs INT8 **{nn['onnx_int8_16step_seconds']:.3f}s**",
            f"- _Note: {nn['note']}_",
        ])
    ml_models = report.get("multilingual_model_comparison")
    if ml_models and ml_models.get("models"):
        lines.extend(["", "## 5. Per-Model Multilingual Proficiency & RAM Gate", ""])
        names = list(ml_models["models"].keys())
        header = "| Lang | " + " | ".join(f"{n.split('-Instruct')[0]} pass / tok/s / output" for n in names) + " |"
        lines.append(header)
        lines.append("|:--|" + "--|" * len(names))
        langs = [c["lang"] for c in MULTILINGUAL_CASES]
        for i, lg in enumerate(langs):
            cells = []
            for n in names:
                m = ml_models["models"][n]
                if "cases" not in m:
                    cells.append("n/a")
                    continue
                c = m["cases"][i]
                mark = "✅" if c["passed"] else "❌"
                out_esc = c["output"].replace("|", "/").replace("`", "'")
                cells.append(f"{mark} ({c['decode_tok_s']:.1f}) `{out_esc}`")
            lines.append(f"| `{lg}` | " + " | ".join(cells) + " |")
        lines.append("")
        for n, m in ml_models["models"].items():
            if "passed" in m:
                lines.append(
                    f"- **{n}** (fresh subprocess, n_ctx={m['n_ctx']}): factual+script **{m['passed']}/{m['total']}**, "
                    f"mean decode **{m['mean_decode_tok_s']:.2f} tok/s**, "
                    f"RSS delta **{m.get('rss_delta_mb', 0):.0f} MB** (process RSS **{m['rss_mb']:.0f} MB**)."
                )
        lines.append("")
        lines.append("### Production RAM Gate Verdicts (Profile A on this host)")
        for mid, g in ml_models["ram_gate"].items():
            verdict = "✅ allowed" if g["allowed_under_active_profile"] else "🚫 blocked"
            lines.append(f"- `{mid}` (~{g['approx_ram_mb']} MB est.): **{verdict}** — {g['reason']}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real XIONA benchmarks")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path")
    parser.add_argument("--markdown", type=Path, default=None, help="Output Markdown path")
    parser.add_argument("--no-gguf", action="store_true")
    parser.add_argument("--no-nn", action="store_true")
    args = parser.parse_args()
    settings = XionaSettings.from_env()
    report = run_all(settings, include_gguf=not args.no_gguf, include_nn=not args.no_nn)
    out = args.out or (settings.project_root / "docs" / "benchmark_results.json")
    md = args.markdown or (settings.project_root / "docs" / "BENCHMARK_RESULTS.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md.write_text(to_markdown(report), encoding="utf-8")
    print(f"Wrote {out}\nWrote {md}")


if __name__ == "__main__":
    main()
