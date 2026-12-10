"""Multilingual Processing Engine component."""
from __future__ import annotations

from xiona.contracts import CapabilityStatus, HealthReport, XionaComponent
from xiona.core.config import XionaSettings
from .detector import DetectionResult, LanguageDetector
from .registry import LanguageInfo, LanguageRegistry
from .translator import LocalTranslator


class MultilingualProcessingEngine(XionaComponent):
    name = "multilingual"

    def __init__(self, settings: XionaSettings) -> None:
        super().__init__()
        self.settings = settings
        self.registry = LanguageRegistry(settings.configs_dir / "languages.yaml")
        self.detector = LanguageDetector(self.registry)
        self.translator = LocalTranslator(
            self.registry, settings.models_dir, settings.network_mode
        )

    def detect(self, text: str) -> DetectionResult:
        return self.detector.detect(text)

    def resolve_language(self, text: str, requested: str = "auto") -> DetectionResult:
        if requested and requested != "auto":
            info = self.registry.get(requested)
            return DetectionResult(
                language=info.code,
                confidence=1.0,
                script=info.script,
                rtl=info.rtl,
                method="user_specified",
                short_text=False,
                alternatives=[],
            )
        return self.detect(text)

    def response_directive(self, lang_code: str) -> str:
        info: LanguageInfo = self.registry.get(lang_code)
        if info.code in ("und", "en"):
            return "Respond in English unless the user asks for another language."
        direction = "right-to-left" if info.rtl else "left-to-right"
        return (
            f"The user is writing in {info.name} ({info.native}, ISO '{info.code}'). "
            f"Respond naturally in {info.name} using native {info.script} script ({direction} text), "
            "unless the user explicitly requests another language."
        )

    def capabilities(self) -> list[CapabilityStatus]:
        nmt_ok, nmt_reason = self.translator.available
        return [
            CapabilityStatus(
                name="multilingual.detection",
                available=True,
                backend="offline_unicode_script+lexical",
                detail=(
                    f"{len(self.registry.priority_codes())} Tier-1 priority languages, "
                    "184 ISO-639-1 codes, script-level identification for 28 scripts."
                ),
            ),
            CapabilityStatus(
                name="multilingual.rtl",
                available=True,
                backend="unicode_script",
                detail="Automatic RTL detection and UI direction for Arab/Hebr/Syrc/Thaa/Nkoo/Adlm scripts.",
            ),
            CapabilityStatus(
                name="multilingual.neural_translation",
                available=nmt_ok,
                backend="nllb-200-local" if nmt_ok else None,
                detail=nmt_reason,
                requires_download=False,
                install_hint="Neural translation remains disabled until a XIONA-owned translation family is trained.",
            ),
        ]

    def health(self) -> HealthReport:
        return HealthReport(
            component=self.name,
            status="ok",
            details={
                "tier_1_languages": self.registry.priority_codes(),
                "iso_639_1_supported": 184,
            },
        )
