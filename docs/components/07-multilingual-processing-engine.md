# 07 — Multilingual Processing Engine

**Source:** `src/xiona/multilingual/{engine,detector,registry,translator}.py`, `configs/languages.yaml`
**Primary class:** `MultilingualProcessingEngine(XionaComponent)`
**Status:** ✅ Detection & RTL available; ⚠️ Neural translation unavailable until local NLLB/M2M100 snapshot is installed

## Responsibility
Script- and lexically-aware language identification, language metadata/normalization, right-to-left handling, native-language response directives, and an optional strictly-local neural translation backend.

## Public Interface
```python
ml = MultilingualProcessingEngine(settings)
det: DetectionResult = ml.detect(text: str)
# DetectionResult: language, confidence, script, rtl, method, short_text, alternatives
det = ml.resolve_language(text="...", requested="auto" | "fa-IR") -> DetectionResult
directive = ml.response_directive(lang_code="fa") -> str
ml.registry.is_rtl(code=..., text=...) -> bool
ml.registry.is_valid_code(code) -> bool
ml.translator.translate(text, source_lang, target_lang) -> dict
```

## Detection Method (`LanguageDetector`)
Hybrid deterministic pipeline (`offline_unicode_script+lexical`), ~**2,137 texts/s**:
1. **Unicode script analysis** (`regex` Unicode properties): Latin, Arabic, Cyrillic, Han, Hiragana, Katakana, Hangul, Devanagari, Bengali, Thai, Hebrew, etc.
2. **Script-specific disambiguation:**
   - Arabic script → Persian (`پ چ ژ گ`, `ی`, ZWNJ, Persian stopwords) vs Arabic (`ة`, `ى`, definite/verbal patterns, stopwords) vs Urdu (`ٹ ڈ ڑ ے ہ`).
   - Cyrillic → Ukrainian (`і ї є ґ`) vs Russian (`ы э ъ ё`, lexical scoring).
   - CJK → Japanese (kana presence) vs Chinese (Han-only) vs Korean (Hangul).
   - Latin → weighted stopword + diacritic signatures across `en`, `de`, `fr`, `es`, `tr`, `it`, `pt`, `nl`, `pl`, `id`, `vi`, etc.
   - Devanagari → Hindi (`हिन्दी` lexical features).
3. **Confidence honesty:** uninformative ASCII (`"42 123"`, `"x86"`) returns `und` or confidence `≤ 0.35` with `short_text=True` rather than hallucinating high certainty.

## Registry & Expandability (`configs/languages.yaml`)
- **Tier-1:** `fa`, `en`, `ar`, `de`, `fr`, `es`, `zh`, `ja`, `ko`, `ru`, `tr`, `hi`.
- **Tier-2:** `it`, `pt`, `nl`, `pl`, `uk`, `ur`, `he`, `id`, `vi`, `th`, `bn`, `sw`, `tl`.
- `normalize()` handles BCP-47 tags (`fa-IR` → `fa`, `zh-Hans` → `zh`, `DE_at` → `de`).
- `is_valid_code()` validates against the full ISO 639-1 code set so new languages can be onboarded by adding metadata (native name, script, RTL, stopwords, `flores_code`) to `languages.yaml` and eval sentences to `learning/evals.py`.

## Local Neural Translation (`LocalTranslator`)
- Uses a **local snapshot only** (`local_files_only=True`) of NLLB-200 / M2M100 via `transformers` with FLORES-200 language codes.
- Never downloads weights implicitly and never calls a cloud translation API. Raises `RuntimeError("Local translation unavailable: …")` (HTTP 503) until installed locally.

## Measured Results & Tests
- 36 native sentences across 12 Tier-1 languages: **Accuracy 1.0000**, **Macro-F1 1.0000**.
- `tests/test_multilingual.py` (8 tests) + per-language F1 bars in the Learning panel.
