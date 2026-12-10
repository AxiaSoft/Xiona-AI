"""Speech Recognition Engine: faster-whisper (CTranslate2 INT8) or whisper.cpp CLI, fully local."""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from xiona.contracts import BaseSTTEngine, CapabilityStatus, HealthReport, XionaComponent
from xiona.core.config import XionaSettings
from xiona.hardware import HardwareOptimizationEngine
from xiona.security import AuditLog, PathGuard


class SpeechRecognitionEngine(XionaComponent, BaseSTTEngine):
    name = "stt"

    def __init__(
        self,
        settings: XionaSettings,
        hardware: HardwareOptimizationEngine,
        audit: AuditLog,
        path_guard: PathGuard,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.hardware = hardware
        self.audit = audit
        self.guard = path_guard
        self._fw_model: Any = None
        self._fw_size: str | None = None

    def _whisper_cpp_models(self) -> list[Path]:
        return []

    def _local_fw_snapshots(self) -> list[str]:
        return []

    def availability(self) -> tuple[bool, str, str | None]:
        return False, (
            "Speech recognition is disabled until XIONA releases its own speech model; "
            "third-party Whisper weights are not loaded."
        ), None

    def transcribe(self, audio_path: Path, language: str | None = None) -> dict[str, Any]:
        ok, reason, fw_path = self.availability()
        if not ok:
            raise RuntimeError(f"Speech recognition unavailable: {reason}")
        resolved = self.guard.resolve(audio_path, must_exist=True)
        t0 = time.perf_counter()
        if fw_path is not None:
            from faster_whisper import WhisperModel

            if self._fw_model is None or self._fw_size != fw_path:
                self._fw_model = WhisperModel(
                    fw_path, device="cpu", compute_type="int8",
                    cpu_threads=self.hardware.active_profile.effective_threads,
                    local_files_only=True,
                )
                self._fw_size = fw_path
            segments_gen, info = self._fw_model.transcribe(
                str(resolved), language=language if language not in ("auto", None) else None,
                vad_filter=True, beam_size=1,
            )
            segments = [
                {"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
                for s in segments_gen
            ]
            text = " ".join(s["text"] for s in segments).strip()
            detected = info.language
            prob = float(info.language_probability)
            backend = "faster-whisper-int8"
        else:
            cli = shutil.which("whisper-cli") or shutil.which("main")
            model_bin = self._whisper_cpp_models()[0]
            out_prefix = self.settings.artifacts_dir / f"stt-{int(time.time() * 1000)}"
            out_prefix.parent.mkdir(parents=True, exist_ok=True)
            cmd = [
                str(cli), "-m", str(model_bin), "-f", str(resolved), "-oj",
                "-of", str(out_prefix), "-t", str(self.hardware.active_profile.effective_threads),
            ]
            if language and language != "auto":
                cmd.extend(["-l", language])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if proc.returncode != 0:
                raise RuntimeError(f"whisper-cli failed: {proc.stderr[-500:]}")
            data = json.loads(out_prefix.with_suffix(".json").read_text("utf-8"))
            chunks = data.get("transcription", [])
            segments = [
                {
                    "start": c.get("offsets", {}).get("from", 0) / 1000.0,
                    "end": c.get("offsets", {}).get("to", 0) / 1000.0,
                    "text": c.get("text", "").strip(),
                }
                for c in chunks
            ]
            text = " ".join(s["text"] for s in segments).strip()
            detected = language or "auto"
            prob = 0.0
            backend = "whisper.cpp"
        elapsed = time.perf_counter() - t0
        self.audit.record("multimodal.stt_transcribed", details={"backend": backend, "seconds": round(elapsed, 3)})
        return {
            "text": text, "segments": segments, "language": detected,
            "language_probability": round(prob, 4), "backend": backend,
            "seconds": round(elapsed, 3),
        }

    def capabilities(self) -> list[CapabilityStatus]:
        ok, reason, _ = self.availability()
        return [
            CapabilityStatus(
                name="multimodal.speech_recognition",
                available=ok,
                backend=reason if ok else None,
                detail=reason,
                requires_download=False,
                install_hint="Unavailable until a XIONA-owned speech model is released.",
            )
        ]

    def health(self) -> HealthReport:
        ok, reason, _ = self.availability()
        return HealthReport(
            component=self.name,
            status="ok" if self._fw_model is not None else ("degraded" if ok else "unavailable"),
            details={"available": ok, "detail": reason},
        )
