from __future__ import annotations

import pytest

from xiona.learning.evals import TIER1_DETECTION_SUITE, evaluate_language_detection


def test_tier1_detection_suite_accuracy(ml):
    report = evaluate_language_detection(ml)
    assert report["samples"] == 36
    assert report["accuracy"] == 1.0
    assert report["macro_f1"] == 1.0
    assert set(report["per_language"].keys()) == set(TIER1_DETECTION_SUITE.keys())


def test_arabic_script_disambiguation(ml):
    fa = ml.detect("من ترجیح می‌دهم که پاسخ‌ها کوتاه باشند.")
    ar = ml.detect("أنا أفضل أن تكون الإجابات مختصرة وواضحة.")
    ur = ml.detect("یہ کتاب بہت اچھی ہے اور میں نے پڑھی")
    assert fa.language == "fa" and fa.rtl is True
    assert ar.language == "ar" and ar.rtl is True
    assert ur.language == "ur" and ur.rtl is True


def test_cjk_and_cyrillic_disambiguation(ml):
    assert ml.detect("今日はいい天気ですね").language == "ja"
    assert ml.detect("안녕하세요 반갑습니다").language == "ko"
    assert ml.detect("机器学习与人工智能").language == "zh"
    assert ml.detect("Привіт, як справи сьогодні?").language == "uk"
    assert ml.detect("Привет, как дела сегодня?").language == "ru"


def test_rtl_by_code_and_native_text(ml):
    reg = ml.registry
    for code in ("fa", "ar", "he", "ur"):
        assert reg.is_rtl(code=code) is True
    for code in ("en", "de", "zh", "hi", "ru"):
        assert reg.is_rtl(code=code) is False
    assert reg.is_rtl(text="این یک متن فارسی است") is True
    assert reg.is_rtl(text="This is plain English text") is False


def test_iso_normalization_and_validity(ml):
    reg = ml.registry
    assert reg.normalize("fa-IR") == "fa"
    assert reg.normalize("zh-Hans") == "zh"
    assert reg.normalize("DE_at") == "de"
    assert reg.is_valid_code("sw")
    assert reg.is_valid_code("tl")
    assert not reg.is_valid_code("xx-invalid")
    assert len(reg.priority_codes()) == 12


def test_uninformative_ascii_has_low_confidence(ml):
    det = ml.detect("42 123 !!!")
    assert det.language == "und"
    det2 = ml.detect("x86")
    assert det2.confidence <= 0.35


def test_translation_unavailable_is_honest_without_network(ml):
    ok, reason = ml.translator.available
    if not ok:
        with pytest.raises(RuntimeError, match="Local translation unavailable"):
            ml.translator.translate("hello", "en", "fa")
    assert isinstance(reason, str) and reason


def test_response_directive_uses_native_metadata(ml):
    directive = ml.response_directive("fa")
    assert "فارسی" in directive and "right-to-left" in directive
