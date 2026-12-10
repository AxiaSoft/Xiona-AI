"""Language metadata registry: ISO-639-1 coverage, native names, scripts, and RTL rules."""
from __future__ import annotations

import unicodedata
from pathlib import Path

import yaml
from pydantic import BaseModel

# Complete ISO 639-1 code set (184 languages). Languages outside the curated YAML
# still receive valid ISO identity + Unicode script detection + RTL handling.
ISO_639_1_CODES = frozenset(
    "aa ab ae af ak am an ar as av ay az ba be bg bh bi bm bn bo br bs ca ce ch co cr cs cu cv cy "
    "da de dv dz ee el en eo es et eu fa ff fi fj fo fr fy ga gd gl gn gu gv ha he hi ho hr ht hu "
    "hy hz ia id ie ig ii ik io is it iu ja jv ka kg ki kj kk kl km kn ko kr ks ku kv kw ky la lb "
    "lg li ln lo lt lu lv mg mh mi mk ml mn mr ms mt my na nb nd ne ng nl nn no nr nv ny oc oj om "
    "or os pa pi pl ps pt qu rm rn ro ru rw sa sc sd se sg si sk sl sm sn so sq sr ss st su sv sw "
    "ta te tg th ti tk tl tn to tr ts tt tw ty ug uk ur uz ve vi vo wa wo xh yi yo za zh zu".split()
)

NATIVE_NAMES: dict[str, str] = {
    "it": "Italiano", "pt": "Português", "nl": "Nederlands", "pl": "Polski",
    "uk": "Українська", "vi": "Tiếng Việt", "th": "ไทย", "id": "Bahasa Indonesia",
    "sw": "Kiswahili", "bn": "বাংলা", "ta": "தமிழ்", "he": "עברית", "ur": "اردو",
    "el": "Ελληνικά", "cs": "Čeština", "sv": "Svenska", "da": "Dansk", "fi": "Suomi",
    "no": "Norsk", "ro": "Română", "hu": "Magyar", "bg": "Български", "sr": "Српски",
    "hr": "Hrvatski", "sk": "Slovenčina", "sl": "Slovenščina", "lt": "Lietuvių",
    "lv": "Latviešu", "et": "Eesti", "ka": "ქართული", "hy": "Հայերեն", "am": "አማርኛ",
    "ml": "മലയാളം", "te": "తెలుగు", "kn": "ಕನ್ನಡ", "mr": "मराठी", "ne": "नेपाली",
    "pa": "ਪੰਜਾਬੀ", "gu": "ગુજરાતી", "si": "සිංහල", "my": "မြန်မာ", "km": "ខ្មែរ",
    "lo": "ລາວ", "az": "Azərbaycan", "kk": "Қазақша", "uz": "Oʻzbekcha",
}


class LanguageInfo(BaseModel):
    code: str
    name: str
    native: str
    script: str
    rtl: bool
    tier: int = 3
    family: str | None = None
    flores_code: str | None = None


FLORES_MAP: dict[str, str] = {
    "fa": "pes_Arab", "en": "eng_Latn", "ar": "arb_Arab", "de": "deu_Latn",
    "fr": "fra_Latn", "es": "spa_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan",
    "ko": "kor_Hang", "ru": "rus_Cyrl", "tr": "tur_Latn", "hi": "hin_Deva",
    "ur": "urd_Arab", "he": "heb_Hebr", "it": "ita_Latn", "pt": "por_Latn",
    "nl": "nld_Latn", "pl": "pol_Latn", "uk": "ukr_Cyrl", "vi": "vie_Latn",
    "th": "tha_Thai", "id": "ind_Latn", "sw": "swh_Latn", "bn": "ben_Beng",
    "ta": "tam_Taml",
}

# Unicode ranges for major scripts (inclusive codepoint bounds).
_SCRIPT_RANGES: list[tuple[str, list[tuple[int, int]]]] = [
    ("Arab", [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)]),
    ("Hebr", [(0x0590, 0x05FF), (0xFB1D, 0xFB4F)]),
    ("Deva", [(0x0900, 0x097F), (0xA8E0, 0xA8FF)]),
    ("Beng", [(0x0980, 0x09FF)]),
    ("Guru", [(0x0A00, 0x0A7F)]),
    ("Gujr", [(0x0A80, 0x0AFF)]),
    ("Orya", [(0x0B00, 0x0B7F)]),
    ("Taml", [(0x0B80, 0x0BFF)]),
    ("Telu", [(0x0C00, 0x0C7F)]),
    ("Knda", [(0x0C80, 0x0CFF)]),
    ("Mlym", [(0x0D00, 0x0D7F)]),
    ("Sinh", [(0x0D80, 0x0DFF)]),
    ("Thai", [(0x0E00, 0x0E7F)]),
    ("Lao", [(0x0E80, 0x0EFF)]),
    ("Tibt", [(0x0F00, 0x0FFF)]),
    ("Mymr", [(0x1000, 0x109F)]),
    ("Geor", [(0x10A0, 0x10FF)]),
    ("Ethi", [(0x1200, 0x137F)]),
    ("Hang", [(0xAC00, 0xD7AF), (0x1100, 0x11FF), (0x3130, 0x318F)]),
    ("Hira", [(0x3040, 0x309F)]),
    ("Kana", [(0x30A0, 0x30FF), (0x31F0, 0x31FF)]),
    ("Hani", [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF)]),
    ("Cyrl", [(0x0400, 0x04FF), (0x0500, 0x052F)]),
    ("Grek", [(0x0370, 0x03FF), (0x1F00, 0x1FFF)]),
    ("Armn", [(0x0530, 0x058F)]),
    ("Khmr", [(0x1780, 0x17FF)]),
    ("Latn", [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F), (0x1E00, 0x1EFF)]),
]

SCRIPT_TO_DEFAULT_LANG: dict[str, str] = {
    "Deva": "hi", "Beng": "bn", "Guru": "pa", "Gujr": "gu", "Orya": "or",
    "Taml": "ta", "Telu": "te", "Knda": "kn", "Mlym": "ml", "Sinh": "si",
    "Thai": "th", "Lao": "lo", "Tibt": "bo", "Mymr": "my", "Geor": "ka",
    "Ethi": "am", "Hang": "ko", "Grek": "el", "Armn": "hy", "Khmr": "km",
    "Hebr": "he",
}

ENGLISH_NAMES: dict[str, str] = {
    "fa": "Persian", "en": "English", "ar": "Arabic", "de": "German", "fr": "French",
    "es": "Spanish", "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "ru": "Russian",
    "tr": "Turkish", "hi": "Hindi", "ur": "Urdu", "he": "Hebrew", "it": "Italian",
    "pt": "Portuguese", "nl": "Dutch", "pl": "Polish", "uk": "Ukrainian", "vi": "Vietnamese",
    "th": "Thai", "id": "Indonesian", "sw": "Swahili", "bn": "Bengali", "ta": "Tamil",
    "el": "Greek", "cs": "Czech", "sv": "Swedish", "ro": "Romanian", "hu": "Hungarian",
}


def detect_scripts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        if cp < 0x41 or unicodedata.category(ch).startswith(("Z", "P", "N", "C")):
            continue
        for script, ranges in _SCRIPT_RANGES:
            if any(lo <= cp <= hi for lo, hi in ranges):
                counts[script] = counts.get(script, 0) + 1
                break
    return counts


class LanguageRegistry:
    def __init__(self, config_path: Path) -> None:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.rtl_scripts: set[str] = set(raw.get("rtl_scripts", ["Arab", "Hebr"]))
        self.default_language: str = raw.get("default_language", "auto")
        self._languages: dict[str, LanguageInfo] = {}
        for tier_key, tier_num in (("tier_1", 1), ("tier_2", 2)):
            for entry in raw.get(tier_key, []):
                code = entry["code"]
                self._languages[code] = LanguageInfo(
                    code=code,
                    name=entry["name"],
                    native=entry["native"],
                    script=entry["script"],
                    rtl=bool(entry["rtl"]),
                    tier=tier_num,
                    family=entry.get("family"),
                    flores_code=FLORES_MAP.get(code),
                )

    def is_valid_code(self, code: str) -> bool:
        base = code.lower().split("-")[0].split("_")[0]
        return base in ISO_639_1_CODES

    def normalize(self, code: str) -> str:
        code = code.strip().lower().replace("_", "-")
        if code in ("zh-cn", "zh-hans", "zh-sg", "zh-tw", "zh-hant", "zh-hk"):
            return "zh"
        if code in ("pes", "prs", "fa-af", "fa-ir"):
            return "fa"
        return code.split("-")[0]

    def get(self, code: str, script_hint: str | None = None) -> LanguageInfo:
        norm = self.normalize(code)
        if norm in self._languages:
            return self._languages[norm]
        script = script_hint or (
            self._languages[norm].script if norm in self._languages else "Latn"
        )
        return LanguageInfo(
            code=norm if self.is_valid_code(norm) else "und",
            name=ENGLISH_NAMES.get(norm, norm.upper()),
            native=NATIVE_NAMES.get(norm, norm),
            script=script,
            rtl=script in self.rtl_scripts,
            tier=3,
            flores_code=FLORES_MAP.get(norm),
        )

    def all_curated(self) -> list[LanguageInfo]:
        return sorted(self._languages.values(), key=lambda x: (x.tier, x.code))

    def priority_codes(self) -> list[str]:
        return [lang.code for lang in self.all_curated() if lang.tier == 1]

    def is_rtl(self, code: str | None = None, text: str | None = None) -> bool:
        if text:
            scripts = detect_scripts(text)
            if scripts:
                dom = max(scripts.items(), key=lambda kv: kv[1])[0]
                if dom in self.rtl_scripts:
                    return True
                if dom not in ("Latn", "Hani"):
                    return False
        if code:
            return self.get(code).rtl
        return False
