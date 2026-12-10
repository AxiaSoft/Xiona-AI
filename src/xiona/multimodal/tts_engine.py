"""Text-to-Speech Engine: Piper-compatible local ONNX neural voices (Python API or CLI)."""
from __future__ import annotations

import shutil
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

from xiona.contracts import BaseTTSEngine, CapabilityStatus, HealthReport, XionaComponent
from xiona.core.config import XionaSettings
from xiona.security import AuditLog


class TextToSpeechEngine(XionaComponent, BaseTTSEngine):
    name = "tts"

    def __init__(self, settings: XionaSettings, audit: AuditLog) -> None:
        super().__init__()
        self.settings = settings
        self.audit = audit
        self.voices_dir = settings.models_dir / "voices"
        self._loaded_voices: dict[str, Any] = {}

    def list_voices(self) -> list[dict[str, Any]]:
        # Third-party voice checkpoints must never be presented as XIONA models.
        return []

    def availability(self) -> tuple[bool, str]:
        return False, (
            "Text-to-speech is disabled until XIONA releases its own speech model; "
            "third-party Piper voices are not loaded."
        )

    def synthesize(
        self, text: str, output_path: Path, voice: str | None = None, length_scale: float = 1.0
    ) -> dict[str, Any]:
        ok, reason = self.availability()
        if not ok:
            raise RuntimeError(f"Text-to-speech unavailable: {reason}")
        voices = self.list_voices()
        chosen = next((v for v in voices if v["id"] == voice), voices[0]) if voice else voices[0]
        if voice and chosen["id"] != voice:
            raise KeyError(f"Voice '{voice}' is not installed. Installed: {[v['id'] for v in voices]}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        onnx_path = Path(chosen["path"])
        try:
            from piper import PiperVoice

            key = str(onnx_path)
            if key not in self._loaded_voices:
                self._loaded_voices[key] = PiperVoice.load(str(onnx_path), config_path=str(onnx_path) + ".json")
            vobj = self._loaded_voices[key]
            with wave.open(str(output_path), "wb") as wav_file:
                vobj.synthesize(text, wav_file)
            backend = "piper-python"
        except ImportError:
            cli = shutil.which("piper")
            assert cli is not None
            proc = subprocess.run(
                [cli, "--model", str(onnx_path), "--config", str(onnx_path) + ".json",
                 "--output_file", str(output_path), "--length_scale", str(length_scale)],
                input=text, capture_output=True, text=True, timeout=120,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"piper failed: {proc.stderr[-500:]}")
            backend = "piper-cli"
        with wave.open(str(output_path), "rb") as wf:
            duration = wf.getnframes() / float(wf.getframerate())
        elapsed = time.perf_counter() - t0
        self.audit.record("multimodal.tts_synthesized", details={"voice": chosen["id"], "duration_s": round(duration, 2)})
        return {
            "output_path": str(output_path), "voice": chosen["id"], "backend": backend,
            "audio_duration_seconds": round(duration, 3), "synthesis_seconds": round(elapsed, 3),
            "realtime_factor": round(elapsed / max(duration, 1e-6), 3),
        }

    def capabilities(self) -> list[CapabilityStatus]:
        ok, reason = self.availability()
        return [
            CapabilityStatus(
                name="multimodal.text_to_speech",
                available=ok,
                backend=reason if ok else None,
                detail=reason,
                requires_download=False,
                install_hint="Unavailable until a XIONA-owned speech model is released.",
            )
        ]

    def health(self) -> HealthReport:
        ok, reason = self.availability()
        return HealthReport(
            component=self.name,
            status="ok" if self._loaded_voices else ("degraded" if ok else "unavailable"),
            details={"available": ok, "detail": reason, "voices": len(self.list_voices())},
        )
