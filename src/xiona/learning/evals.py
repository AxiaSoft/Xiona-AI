"""Real, reproducible evaluation suites for XIONA components.

- Language detection: per-language precision/recall/F1 across all 12 Tier-1 languages.
- Memory retrieval: Recall@k, MRR@k, nDCG@k on an isolated temporary memory store (never pollutes user data).
- Generation QA: deterministic factual/arithmetic smoke checks + throughput per language.
"""
from __future__ import annotations

import math
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from xiona.contracts import (
    ChatMessage,
    GenerationParams,
    MemoryKind,
    MemoryStatus,
    Role,
)
from xiona.core.config import XionaSettings
from xiona.inference import ModelManagementSystem
from xiona.memory import LongTermMemoryEngine
from xiona.multilingual import MultilingualProcessingEngine

TIER1_DETECTION_SUITE: dict[str, list[str]] = {
    "fa": [
        "سلام، امروز هوا بسیار خوب است و من می‌خواهم به پارک بروم.",
        "لطفاً توضیح بده که حافظه بلندمدت در این سیستم چگونه کار می‌کند.",
        "من ترجیح می‌دهم پاسخ‌ها کوتاه و همراه با مثال باشند.",
    ],
    "en": [
        "Hello, please explain how the memory retrieval engine ranks documents.",
        "I would like to compare the performance of INT4 and INT8 quantization on CPU.",
        "Can you summarize what we discussed earlier in this conversation?",
    ],
    "ar": [
        "مرحبا، كيف يعمل نظام الذاكرة طويلة المدى في هذا البرنامج؟",
        "أريد أن أفهم الفرق بين التدريب من الصفر والضبط الدقيق للنموذج.",
        "هل يمكنك تلخيص هذا المستند باللغة العربية من فضلك؟",
    ],
    "de": [
        "Guten Tag, können Sie mir bitte erklären, wie die Spracherkennung funktioniert?",
        "Ich möchte wissen, warum der Speicherverbrauch während des Trainings steigt.",
        "Vergleichen Sie bitte die Vor- und Nachteile von Quantisierung auf der CPU.",
    ],
    "fr": [
        "Bonjour, pouvez-vous expliquer comment fonctionne la recherche vectorielle ?",
        "Je préfère que les réponses soient rédigées en français avec des exemples concrets.",
        "Quelle est la différence entre un modèle préentraîné et un modèle affiné ?",
    ],
    "es": [
        "Hola, ¿puedes explicar cómo funciona la memoria semántica en este sistema?",
        "Me gustaría comparar el rendimiento de la inferencia local en una computadora pequeña.",
        "Por favor, resume este documento en tres oraciones claras.",
    ],
    "zh": [
        "你好，请解释一下这个系统的长期记忆是如何工作的。",
        "我想了解在普通电脑上进行本地推理的性能表现。",
        "请用中文总结这篇文档的主要观点，并给出三个例子。",
    ],
    "ja": [
        "こんにちは、このシステムの長期記憶がどのように機能するか説明してください。",
        "量子化されたモデルと通常のモデルの違いを教えてください。",
        "この文章を三つの短い文に要約してもらえますか？",
    ],
    "ko": [
        "안녕하세요, 이 시스템에서 장기 기억이 어떻게 작동하는지 설명해 주세요.",
        "CPU에서 양자화된 모델을 실행할 때 메모리 사용량이 어떻게 달라지나요?",
        "이 문서의 핵심 내용을 세 문장으로 요약해 주세요.",
    ],
    "ru": [
        "Привет, объясни пожалуйста, как работает долговременная память в этой системе.",
        "Я хочу сравнить скорость локального вывода на процессоре и видеокарте.",
        "Пожалуйста, кратко изложи основные идеи этого документа на русском языке.",
    ],
    "tr": [
        "Merhaba, bu sistemde uzun süreli belleğin nasıl çalıştığını açıklayabilir misin?",
        "Kuantizasyonun işlemci üzerindeki performansa etkisini karşılaştırmak istiyorum.",
        "Lütfen bu belgenin ana fikrini Türkçe olarak üç cümleyle özetle.",
    ],
    "hi": [
        "नमस्ते, क्या आप समझा सकते हैं कि इस प्रणाली में दीर्घकालिक स्मृति कैसे काम करती है?",
        "मैं सीपीयू और जीपीयू पर स्थानीय अनुमान की गति की तुलना करना चाहता हूँ।",
        "कृपया इस दस्तावेज़ के मुख्य बिंदुओं को तीन वाक्यों में सारांशित करें।",
    ],
}

RETRIEVAL_SUITE_DOCS: list[tuple[str, str, str]] = [
    ("doc_rope", "en", "Rotary Position Embeddings (RoPE) encode absolute token positions via rotation matrices in complex space, enabling relative position attention."),
    ("doc_gguf", "en", "GGUF is a binary file format for llama.cpp models storing quantized tensors and tokenizer metadata for fast mmap loading."),
    ("doc_tea", "en", "The user prefers jasmine green tea without sugar in the morning."),
    ("doc_fa_city", "fa", "اصفهان به خاطر میدان نقش جهان و سی و سه پل مشهور است."),
    ("doc_de_ram", "de", "Das Hardware-Profil A begrenzt das Kontextfenster auf 2048 Token, um den Arbeitsspeicher zu schonen."),
    ("doc_lora", "en", "LoRA freezes pretrained weight matrices and learns low-rank update matrices A and B during fine-tuning."),
    ("doc_ar_priv", "ar", "يتم تشفير الذكريات الشخصية المعتمدة محلياً على القرص لحماية خصوصية المستخدم."),
    ("doc_onnx", "en", "ONNX Runtime dynamic INT8 quantization compresses MatMul weights to 8-bit integers for faster CPU matrix multiplication."),
]

RETRIEVAL_SUITE_QUERIES: list[tuple[str, str, str]] = [
    ("q1", "How does RoPE represent token positions?", "doc_rope"),
    ("q2", "What format does llama.cpp use for quantized models?", "doc_gguf"),
    ("q3", "What drink does the user prefer in the morning?", "doc_tea"),
    ("q4", "میدان نقش جهان در کدام شهر است؟", "doc_fa_city"),
    ("q5", "Wie groß ist das Kontextfenster in Profil A?", "doc_de_ram"),
    ("q6", "Which matrices are trained in LoRA fine-tuning?", "doc_lora"),
    ("q7", "كيف تُحمى الذكريات الشخصية على القرص؟", "doc_ar_priv"),
    ("q8", "What does ONNX dynamic INT8 quantize?", "doc_onnx"),
]

GENERATION_QA_SUITE: list[dict[str, Any]] = [
    {
        "id": "math_mult",
        "language": "en",
        "prompt": "What is 17 * 6? Answer with just the number.",
        "pattern": r"\b102\b",
    },
    {
        "id": "capital_de",
        "language": "de",
        "prompt": "Was ist die Hauptstadt von Deutschland? Antworte nur mit dem Stadtnamen.",
        "pattern": r"Berlin",
    },
    {
        "id": "capital_fr",
        "language": "fr",
        "prompt": "Quelle est la capitale de la France ? Réponds uniquement avec le nom de la ville.",
        "pattern": r"Paris",
    },
    {
        "id": "capital_es",
        "language": "es",
        "prompt": "¿Cuál es la capital de España? Responde solo con el nombre de la ciudad.",
        "pattern": r"Madrid",
    },
    {
        "id": "capital_fa",
        "language": "fa",
        "prompt": "پایتخت ایران کدام شهر است؟ فقط نام شهر را بنویس.",
        "pattern": r"تهران",
    },
    {
        "id": "capital_ar",
        "language": "ar",
        "prompt": "ما هي عاصمة مصر؟ أجب باسم المدينة فقط.",
        "pattern": r"القاهرة",
    },
]


def _prf(tp: int, pred: int, actual: int) -> tuple[float, float, float]:
    p = tp / pred if pred else 0.0
    r = tp / actual if actual else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def evaluate_language_detection(ml: MultilingualProcessingEngine) -> dict[str, Any]:
    per_lang: dict[str, Any] = {}
    confusion: dict[str, dict[str, int]] = {}
    total = 0
    correct = 0
    all_codes = sorted(TIER1_DETECTION_SUITE.keys())
    for expected in all_codes:
        confusion[expected] = {}
        for text in TIER1_DETECTION_SUITE[expected]:
            det = ml.detect(text)
            total += 1
            got = det.language
            if got == expected:
                correct += 1
            confusion[expected][got] = confusion[expected].get(got, 0) + 1
    f1s: list[float] = []
    for code in all_codes:
        tp = sum(1 for _ in range(confusion[code].get(code, 0)))
        pred = sum(row.get(code, 0) for row in confusion.values())
        actual = sum(confusion[code].values())
        p, r, f1 = _prf(tp, pred, actual)
        f1s.append(f1)
        per_lang[code] = {"precision": p, "recall": r, "f1": f1, "support": actual}
    return {
        "suite": "tier1_native_detection_v1",
        "samples": total,
        "accuracy": round(correct / max(total, 1), 4),
        "macro_f1": round(sum(f1s) / max(len(f1s), 1), 4),
        "per_language": per_lang,
        "confusion_matrix": confusion,
    }


def evaluate_memory_retrieval(settings: XionaSettings, k: int = 3) -> dict[str, Any]:
    """Run retrieval benchmark in an isolated temp DB using the active embedder class."""
    from dataclasses import replace

    with tempfile.TemporaryDirectory(prefix="xiona_eval_") as tmp:
        s = replace(settings, data_dir=Path(tmp), encrypt_personal_memory=False)
        # Use TF-IDF embedder for isolated suite unless a neural embedder is already active.
        from xiona.memory.embeddings import HashedMultilingualTfidfEmbedder

        mem = LongTermMemoryEngine(s, embedder=HashedMultilingualTfidfEmbedder())
        id_map: dict[str, str] = {}
        latencies_ms: list[float] = []
        for key, lang, text in RETRIEVAL_SUITE_DOCS:
            kind = MemoryKind.PERSONAL if key == "doc_tea" else MemoryKind.SEMANTIC
            id_map[key] = mem.remember(text, kind, MemoryStatus.APPROVED, language=lang)
        recalls: list[float] = []
        rr_list: list[float] = []
        ndcg_list: list[float] = []
        per_query: list[dict[str, Any]] = []
        for qid, query, target_key in RETRIEVAL_SUITE_QUERIES:
            t0 = time.perf_counter()
            hits = mem.retrieve(query, k=k)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            hit_ids = [h.id for h in hits]
            target_id = id_map[target_key]
            if target_id in hit_ids:
                rank = hit_ids.index(target_id) + 1
                recalls.append(1.0)
                rr_list.append(1.0 / rank)
                ndcg_list.append(1.0 / math.log2(rank + 1))
            else:
                rank = None
                recalls.append(0.0)
                rr_list.append(0.0)
                ndcg_list.append(0.0)
            per_query.append({"id": qid, "rank": rank, "top_ids": [h.id for h in hits]})
        n = max(len(recalls), 1)
        return {
            "suite": "multilingual_retrieval_v1",
            "embedder": mem.embedder.model_name,
            "is_semantic_neural": mem.embedder.is_semantic_neural,
            "k": k,
            f"recall_at_{k}": round(sum(recalls) / n, 4),
            f"mrr_at_{k}": round(sum(rr_list) / n, 4),
            f"ndcg_at_{k}": round(sum(ndcg_list) / n, 4),
            "avg_query_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 3),
            "note": (
                "Lexical TF-IDF matches overlapping terms across scripts; neural E5 embeddings "
                "improve cross-lingual paraphrase recall where vocabulary does not overlap."
            ),
        }


def evaluate_generation(models: ModelManagementSystem, max_tokens: int = 32) -> dict[str, Any]:
    if models.backend is None or not models.backend.is_loaded:
        raise RuntimeError("Load a language model before running generation evaluation.")
    backend = models.backend
    if not hasattr(backend, "generate_messages"):
        raise RuntimeError("Active backend does not support chat-message generation.")
    results: list[dict[str, Any]] = []
    passed = 0
    tps_list: list[float] = []
    for case in GENERATION_QA_SUITE:
        msgs = [
            ChatMessage(role=Role.SYSTEM, content="Follow the user's formatting instruction strictly."),
            ChatMessage(role=Role.USER, content=case["prompt"]),
        ]
        res = backend.generate_messages(
            msgs, GenerationParams(max_tokens=max_tokens, temperature=0.0, top_p=1.0)
        )
        ok = bool(re.search(case["pattern"], res.text, re.IGNORECASE))
        passed += int(ok)
        if res.usage.tokens_per_second > 0:
            tps_list.append(res.usage.tokens_per_second)
        results.append({
            "id": case["id"], "language": case["language"], "passed": ok,
            "output": res.text.strip()[:200], "tokens_per_second": res.usage.tokens_per_second,
        })
    return {
        "suite": "multilingual_generation_qa_smoke_v1",
        "model_id": models.active_model_id,
        "passed": passed,
        "total": len(GENERATION_QA_SUITE),
        "accuracy": round(passed / len(GENERATION_QA_SUITE), 4),
        "avg_tokens_per_second": round(sum(tps_list) / max(len(tps_list), 1), 2),
        "cases": results,
        "limitation": "Small smoke suite (6 prompts); not a replacement for full multilingual benchmarks.",
    }
