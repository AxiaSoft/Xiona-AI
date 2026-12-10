"""Offline language detection: Unicode script analysis + per-language lexical scoring.

No network calls, no model download required. For ambiguous short Latin-script strings,
confidence is intentionally conservative rather than overstated.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from pydantic import BaseModel

from .registry import SCRIPT_TO_DEFAULT_LANG, LanguageRegistry, detect_scripts

_TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# High-frequency function words (stopwords) — far more discriminative than content words.
_STOPWORDS: dict[str, set[str]] = {
    "en": {"the", "and", "is", "are", "of", "to", "in", "it", "you", "that", "this", "for", "with", "was", "on", "have", "not", "what", "how", "can", "please", "hello", "my", "your", "we", "i", "why", "do", "does", "me", "tell", "explain", "write", "an", "or", "if", "but", "from", "by", "as"},
    "de": {"der", "die", "das", "und", "ist", "sind", "nicht", "ein", "eine", "einer", "mit", "auf", "für", "von", "zu", "im", "ich", "du", "sie", "wir", "wie", "was", "bitte", "hallo", "kann", "können", "auch", "sich", "als", "den", "dem", "des"},
    "fr": {"le", "la", "les", "et", "est", "sont", "un", "une", "des", "du", "de", "dans", "pour", "avec", "que", "qui", "je", "tu", "vous", "nous", "il", "elle", "pas", "sur", "au", "aux", "ce", "cette", "comment", "bonjour", "merci", "être", "avoir"},
    "es": {"el", "la", "los", "las", "y", "es", "son", "un", "una", "de", "del", "en", "para", "por", "con", "que", "como", "yo", "tú", "usted", "nosotros", "no", "se", "su", "sus", "al", "este", "esta", "hola", "gracias", "qué", "cómo", "muy"},
    "tr": {"ve", "bir", "bu", "için", "ile", "değil", "var", "yok", "ben", "sen", "biz", "siz", "onlar", "ne", "nasıl", "çok", "daha", "olarak", "ama", "gibi", "merhaba", "teşekkür", "lütfen", "olan", "şu", "da", "de", "mi", "mı", "mu", "mü"},
    "it": {"il", "lo", "la", "gli", "le", "e", "è", "sono", "un", "uno", "una", "di", "del", "della", "in", "per", "con", "che", "non", "si", "io", "tu", "noi", "questo", "questa", "come", "ciao", "grazie", "anche", "più", "nel", "alla"},
    "pt": {"o", "a", "os", "as", "e", "é", "são", "um", "uma", "de", "do", "da", "em", "no", "na", "para", "por", "com", "que", "não", "se", "eu", "você", "nós", "este", "esta", "como", "olá", "obrigado", "mais", "muito"},
    "nl": {"de", "het", "een", "en", "is", "zijn", "van", "in", "op", "voor", "met", "niet", "dat", "dit", "ik", "je", "jij", "u", "wij", "we", "hoe", "wat", "hallo", "dank", "als", "ook", "aan", "te"},
    "pl": {"i", "w", "z", "na", "do", "nie", "jest", "się", "to", "że", "jak", "co", "dla", "przez", "po", "za", "od", "czy", "dziękuję", "tak", "ale", "tego", "można"},
    "id": {"yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "adalah", "tidak", "saya", "anda", "kami", "mereka", "apa", "bagaimana", "bisa", "akan", "pada", "juga", "terima", "kasih", "halo"},
    "sw": {"na", "ya", "wa", "ni", "kwa", "katika", "kwa", "la", "cha", "za", "hii", "hilo", "siyo", "ndiyo", "mimi", "wewe", "sisi", "nini", "vipi", "asante", "hujambo", "au", "lakini"},
    "vi": {"và", "là", "củ", "của", "trong", "cho", "với", "không", "có", "này", "đó", "tôi", "bạn", "chúng", "gì", "như", "thế", "nào", "cảm", "ơn", "xin", "chào", "được", "một", "các", "những", "người"},
}

_DIACRITIC_HINTS: dict[str, set[str]] = {
    "de": set("äöüß"),
    "fr": set("àâçéèêëîïôùûœ"),
    "es": set("áéíóúñ¿¡"),
    "tr": set("ğışçöüİ"),
    "pl": set("ąćęłńóśźż"),
    "pt": set("ãõâêôáéíóúç"),
    "vi": set("ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"),
}

_FA_STOPWORDS = {"در", "به", "از", "که", "این", "را", "با", "است", "برای", "آن", "یک", "خود", "می", "شد", "های", "من", "تو", "ما", "شما", "سلام", "چیست", "چطور", "هست", "نیست", "هم", "بر"}
_AR_STOPWORDS = {"في", "من", "على", "إلى", "الى", "هذا", "هذه", "التي", "الذي", "كان", "كانت", "مع", "عن", "لا", "ما", "هو", "هي", "مرحبا", "كيف", "ماذا", "ليس", "كل", "بعد", "قبل", "أن", "ان"}
_UR_STOPWORDS = {"میں", "کے", "کی", "کا", "ہے", "ہیں", "اور", "سے", "پر", "کو", "یہ", "وہ", "نہیں", "کیا", "کیسے", "آپ", "ہم"}


class DetectionResult(BaseModel):
    language: str
    confidence: float
    script: str
    rtl: bool
    method: str
    short_text: bool
    alternatives: list[dict[str, str | float]]


def _softmax_conf(scores: dict[str, float]) -> tuple[str, float, list[dict[str, str | float]]]:
    if not scores:
        return "und", 0.0, []
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_lang, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    if top_score <= 0:
        return top_lang, 0.15, [{"language": k, "score": round(v, 3)} for k, v in ranked[:3]]
    # Margin-based confidence calibrated conservatively for short inputs.
    margin = (top_score - second_score) / max(top_score, 1e-6)
    strength = 1.0 - math.exp(-top_score / 2.5)
    conf = min(0.99, max(0.20, 0.35 * strength + 0.64 * margin * strength))
    alts = [{"language": k, "score": round(v, 3)} for k, v in ranked[:3] if v > 0]
    return top_lang, round(conf, 3), alts


class LanguageDetector:
    def __init__(self, registry: LanguageRegistry) -> None:
        self.registry = registry

    def detect(self, text: str) -> DetectionResult:
        cleaned = text.strip()
        tokens = [t.lower() for t in _TOKEN_RE.findall(cleaned)]
        short = len(tokens) < 4
        scripts = detect_scripts(cleaned)

        if not scripts:
            return DetectionResult(
                language="und", confidence=0.0, script="Zzzz", rtl=False,
                method="no_alphabetic_characters", short_text=True, alternatives=[],
            )

        dom_script = max(scripts.items(), key=lambda kv: kv[1])[0]

        # Japanese uses kana alongside Han; Korean uses Hangul; Chinese uses Han alone.
        if scripts.get("Hira", 0) + scripts.get("Kana", 0) > 0:
            return DetectionResult(
            language="ja", confidence=0.99, script="Jpan", rtl=False, method="unicode_kana", short_text=short, alternatives=[],
        )
        if dom_script == "Hang":
            return DetectionResult(
            language="ko", confidence=0.99, script="Kore", rtl=False, method="unicode_hangul", short_text=short, alternatives=[],
        )
        if dom_script in ("Hani", "Hira", "Kana"):
            return DetectionResult(
                language="zh",
                confidence=0.97 if len(cleaned) >= 2 else 0.8,
                script="Hans",
                rtl=False,
                method="unicode_han",
                short_text=short,
                alternatives=[],
            )

        if dom_script == "Arab":
            return self._detect_arabic_script(cleaned, tokens, scripts["Arab"], short)

        if dom_script == "Cyrl":
            if re.search(r"[іїєґІЇЄҐ]", cleaned):
                return DetectionResult(
            language="uk", confidence=0.96, script="Cyrl", rtl=False, method="unicode_cyrillic_uk", short_text=short, alternatives=[],
        )
            if re.search(r"[ўЎ]", cleaned):
                return DetectionResult(
            language="be", confidence=0.92, script="Cyrl", rtl=False, method="unicode_cyrillic_be", short_text=short, alternatives=[],
        )
            return DetectionResult(
            language="ru", confidence=0.95 if not short else 0.75, script="Cyrl", rtl=False, method="unicode_cyrillic", short_text=short, alternatives=[],
        )

        if dom_script == "Latn":
            return self._detect_latin(cleaned, tokens, scripts["Latn"], short)

        lang = SCRIPT_TO_DEFAULT_LANG.get(dom_script, "und")
        info = self.registry.get(lang, script_hint=dom_script)
        conf = 0.95 if len(cleaned) >= 4 else 0.75
        return DetectionResult(
            language=lang, confidence=conf, script=dom_script, rtl=info.rtl,
            method=f"unicode_script_{dom_script.lower()}", short_text=short, alternatives=[],
        )

    def _detect_arabic_script(
        self, text: str, tokens: list[str], n_chars: int, short: bool
    ) -> DetectionResult:
        fa_chars = len(re.findall(r"[پچژگی]", text))
        # Persian ی/ک (U+06CC/U+06A9) are distinct from Arabic ي/ك (U+064A/U+0643).
        ar_forms = len(re.findall(r"[يكةأإآ]", text))
        ur_chars = len(re.findall(r"[ٹڈڑںہھ]", text))
        counts = Counter(tokens)
        fa_score = fa_chars * 1.5 + sum(counts[w] for w in _FA_STOPWORDS) * 2.0
        ar_score = ar_forms * 1.2 + sum(counts[w] for w in _AR_STOPWORDS) * 2.0
        ur_score = ur_chars * 2.0 + sum(counts[w] for w in _UR_STOPWORDS) * 2.0
        if ur_score > 0 and ur_score >= max(fa_score, ar_score):
            scores = {"ur": ur_score + 0.5, "fa": fa_score, "ar": ar_score}
        elif fa_score == 0 and ar_score == 0:
            # Generic Arabic script without distinctive letters/words: slight prior to Arabic,
            # low confidence because short Persian/Arabic tokens can overlap.
            scores = {"ar": 0.6, "fa": 0.4}
        else:
            scores = {"fa": fa_score + (0.3 if fa_chars else 0.0), "ar": ar_score, "ur": ur_score}
        lang, conf, alts = _softmax_conf(scores)
        if short:
            conf = min(conf, 0.82)
        return DetectionResult(
            language=lang, confidence=conf, script="Arab", rtl=True, method="script_arab+lexical", short_text=short, alternatives=alts,
        )

    def _detect_latin(self, text: str, tokens: list[str], n_chars: int, short: bool) -> DetectionResult:
        counts = Counter(tokens)
        lower_chars = set(text)
        scores: dict[str, float] = {}
        for lang, words in _STOPWORDS.items():
            hits = sum(min(counts[w], 3) for w in words)
            # Extra weight for longer function words (less collision across Romance/Germanic languages)
            weighted = sum(min(counts[w], 3) * (1.6 if len(w) >= 4 else 1.0) for w in words if w in counts)
            diac = sum(1 for c in lower_chars if c in _DIACRITIC_HINTS.get(lang, set()))
            if weighted > 0 or diac > 0:
                scores[lang] = weighted + diac * 0.8 + hits * 0.1
        if not scores:
            # Uninformative ASCII like "OK", "test", "AI": default English with low confidence.
            return DetectionResult(
                language="en", confidence=0.30, script="Latn", rtl=False,
                method="latin_fallback_uninformative", short_text=True, alternatives=[],
            )
        lang, conf, alts = _softmax_conf(scores)
        if short:
            conf = min(conf, 0.80)
        return DetectionResult(
            language=lang, confidence=conf, script="Latn", rtl=False, method="stopword+diacritic_lexical", short_text=short, alternatives=alts,
        )
