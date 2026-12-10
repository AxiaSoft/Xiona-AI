"""Hardware Optimization Engine: owns snapshots, active profile, and memory-budget gates."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from xiona.contracts import CapabilityStatus, HealthReport, XionaComponent
from xiona.core.config import XionaSettings
from .detector import HardwareSnapshot, detect_hardware, detect_memory
from .profiles import ActiveProfile, ProfileSelector


class HardwareOptimizationEngine(XionaComponent):
    name = "hardware"

    def __init__(self, settings: XionaSettings) -> None:
        super().__init__()
        self.settings = settings
        self.selector = ProfileSelector(settings.configs_dir / "profiles.yaml")
        self.snapshot: HardwareSnapshot = detect_hardware()
        self.active_profile: ActiveProfile = self.selector.select(
            self.snapshot, settings.profile_override
        )

    def refresh(self) -> ActiveProfile:
        """Re-evaluate memory pressure before heavy allocations without re-paying full CPU probe."""
        self.snapshot.memory = detect_memory()
        proc_rss = self.snapshot.process_rss_mb
        try:
            import psutil, os

            proc_rss = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 1)
        except Exception:
            pass
        self.snapshot.process_rss_mb = proc_rss
        self.active_profile = self.selector.select(self.snapshot, self.settings.profile_override)
        return self.active_profile

    def full_probe(self, override: str | None = None) -> HardwareSnapshot:
        self.snapshot = detect_hardware()
        self.active_profile = self.selector.select(
            self.snapshot, override or self.settings.profile_override
        )
        return self.snapshot

    def can_allocate(self, estimated_mb: float, reserve_mb: float = 192.0) -> tuple[bool, str]:
        """Gate model loading so XIONA refuses allocations that would OOM the host."""
        self.refresh()
        avail = self.snapshot.memory.available_mb - reserve_mb
        budget = min(avail, self.active_profile.model_ram_budget_mb)
        if estimated_mb <= budget:
            return True, f"Fits budget ({estimated_mb:.0f} MB <= {budget:.0f} MB)"
        return (
            False,
            f"Estimated {estimated_mb:.0f} MB exceeds safe RAM budget {budget:.0f} MB "
            f"(available={self.snapshot.memory.available_mb:.0f} MB). "
            "Choose a smaller model or stronger quantization.",
        )

    def runtime_options(self) -> dict[str, Any]:
        ap = self.active_profile
        return {
            "n_ctx": ap.effective_n_ctx,
            "n_threads": ap.effective_threads,
            "n_batch": ap.spec.n_batch,
            "n_gpu_layers": ap.gpu_layers,
            "max_tokens": ap.spec.max_new_tokens,
            "parallel_slots": ap.spec.parallel_slots,
        }

    def capabilities(self) -> list[CapabilityStatus]:
        cpu = self.snapshot.cpu
        return [
            CapabilityStatus(
                name="hardware.auto_profile",
                available=True,
                backend=self.active_profile.spec.name.value,
                detail="; ".join(self.active_profile.reasons),
            ),
            CapabilityStatus(
                name="hardware.simd_acceleration",
                available=cpu.simd_level != "baseline",
                backend=cpu.simd_level,
                detail=f"{cpu.physical_cores} physical / {cpu.logical_cores} logical cores",
            ),
            CapabilityStatus(
                name="hardware.gpu_acceleration",
                available=bool(self.snapshot.gpus),
                backend=self.snapshot.gpus[0].backend if self.snapshot.gpus else None,
                detail=(
                    ", ".join(g.name for g in self.snapshot.gpus)
                    if self.snapshot.gpus
                    else "No supported GPU detected; running CPU inference."
                ),
            ),
            CapabilityStatus(
                name="hardware.memory_watchdog",
                available=True,
                backend="psutil+cgroup",
                detail=f"pressure={self.active_profile.pressure_level}",
            ),
        ]

    def health(self) -> HealthReport:
        ap = self.active_profile
        return HealthReport(
            component=self.name,
            status="degraded" if ap.pressure_level == "critical" else "ok",
            details={
                "profile": ap.spec.name.value,
                "available_ram_mb": self.snapshot.memory.available_mb,
                "process_rss_mb": self.snapshot.process_rss_mb,
                "pressure": ap.pressure_level,
                "effective_n_ctx": ap.effective_n_ctx,
                "threads": ap.effective_threads,
            },
        )
