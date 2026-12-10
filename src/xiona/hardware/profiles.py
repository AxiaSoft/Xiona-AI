"""Profile selection (A/B/C), quantization ranking, and dynamic resource budgeting."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from xiona.contracts import ProfileName
from .detector import HardwareSnapshot

PROFILE_ORDER = [
    ProfileName.LOW_END,
    ProfileName.STANDARD,
    ProfileName.HIGH_PERFORMANCE,
]


class ProfileSpec(BaseModel):
    name: ProfileName
    label: str
    min_available_ram_mb: float
    min_total_ram_mb: float
    max_recommended_model_params_b: float
    preferred_quantizations: list[str]
    n_ctx: int
    max_new_tokens: int
    n_batch: int
    thread_fraction: float
    memory_budget_fraction: float
    parallel_slots: int
    allow_local_image_gen: bool
    image_max_side: int
    reasoning_passes: int
    embedding_batch_size: int


class ActiveProfile(BaseModel):
    spec: ProfileSpec
    auto_selected: bool
    reasons: list[str]
    degraded: bool = False
    effective_n_ctx: int
    effective_threads: int
    model_ram_budget_mb: float
    gpu_layers: int | str = 0
    pressure_level: str = "normal"  # normal | warn | critical


class ProfileSelector:
    def __init__(self, config_path: Path) -> None:
        raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.specs: dict[ProfileName, ProfileSpec] = {}
        for key, val in raw["profiles"].items():
            pname = ProfileName(key)
            self.specs[pname] = ProfileSpec(name=pname, **val)
        thresh = raw.get("pressure_thresholds", {})
        self.warn_ratio = float(thresh.get("warn_available_ratio", 0.25))
        self.critical_ratio = float(thresh.get("critical_available_ratio", 0.12))
        self.ctx_floor = int(thresh.get("degraded_n_ctx_floor", 512))

    def select(self, hw: HardwareSnapshot, override: str = "auto") -> ActiveProfile:
        reasons: list[str] = []
        auto = override == "auto"
        if not auto:
            chosen = ProfileName(override)
            reasons.append(f"Profile forced by configuration: {chosen.value}")
        else:
            chosen = ProfileName.LOW_END
            mem = hw.memory
            cores = hw.cpu.effective_cores
            has_gpu = bool(hw.gpus)
            # Highest profile whose RAM constraints are met.
            for pname in PROFILE_ORDER:
                spec = self.specs[pname]
                if mem.total_mb < spec.min_total_ram_mb:
                    reasons.append(
                        f"{pname.value}: needs >= {spec.min_total_ram_mb:.0f} MB total RAM, "
                        f"have {mem.total_mb:.0f} MB"
                    )
                    continue
                if pname == ProfileName.HIGH_PERFORMANCE:
                    if not (has_gpu or cores >= 16):
                        reasons.append(
                            "high_performance: requires a GPU or >= 16 effective CPU cores"
                        )
                        continue
                    if not has_gpu and mem.available_mb < spec.min_available_ram_mb:
                        reasons.append("high_performance (CPU-only): insufficient available RAM")
                        continue
                chosen = pname
            if chosen == ProfileName.LOW_END:
                reasons.append(
                    f"Selected low_end: {cores:g} effective cores, "
                    f"{mem.available_mb:.0f}/{mem.total_mb:.0f} MB RAM available, "
                    f"SIMD={hw.cpu.simd_level}, GPUs={len(hw.gpus)}"
                )
            elif chosen == ProfileName.STANDARD:
                reasons.append(
                    f"Selected standard: {mem.total_mb:.0f} MB RAM, {cores:g} effective cores"
                )
            else:
                reasons.append(
                    f"Selected high_performance: GPU={bool(hw.gpus)}, cores={cores:g}, "
                    f"RAM={mem.total_mb:.0f} MB"
                )

        spec = self.specs[chosen]
        ratio = hw.memory.available_ratio
        pressure = "normal"
        degraded = False
        effective_ctx = spec.n_ctx
        if ratio < self.critical_ratio:
            pressure = "critical"
            degraded = True
            effective_ctx = max(self.ctx_floor, spec.n_ctx // 4)
            reasons.append(
                f"Critical memory pressure ({ratio:.1%} free): context reduced to {effective_ctx}"
            )
        elif ratio < self.warn_ratio:
            pressure = "warn"
            degraded = True
            effective_ctx = max(self.ctx_floor, spec.n_ctx // 2)
            reasons.append(
                f"Elevated memory pressure ({ratio:.1%} free): context reduced to {effective_ctx}"
            )

        # On 2-core VMs, cap context further so KV cache + weights fit comfortably in RAM.
        if hw.cpu.effective_cores <= 2 and not hw.gpus and hw.memory.total_mb <= 4096:
            capped = min(effective_ctx, 2048)
            if capped < effective_ctx:
                reasons.append(f"Small CPU-only VM: context capped at {capped} tokens")
            effective_ctx = capped

        # Use effective logical cores (respecting cgroup quotas/affinity). Measured on 1P/2L Xeon:
        # steady-state GGUF decode is ~59% faster at 2 threads than 1 (21.2 vs 13.4 tok/s).
        threads = max(
            1, min(hw.cpu.logical_cores, int(hw.cpu.effective_cores * spec.thread_fraction))
        )
        budget_mb = hw.memory.available_mb * spec.memory_budget_fraction
        gpu_layers: int | str = -1 if hw.gpus else 0

        return ActiveProfile(
            spec=spec,
            auto_selected=auto,
            reasons=reasons,
            degraded=degraded,
            effective_n_ctx=effective_ctx,
            effective_threads=threads,
            model_ram_budget_mb=round(budget_mb, 1),
            gpu_layers=gpu_layers,
            pressure_level=pressure,
        )

    def rank_quantizations(self, profile: ProfileName, candidates: list[str]) -> list[str]:
        prefs = self.specs[profile].preferred_quantizations

        def score(q: str) -> tuple[int, str]:
            qu = q.upper()
            for idx, pref in enumerate(prefs):
                if pref.upper() in qu:
                    return (idx, q)
            return (len(prefs), q)

        return sorted(candidates, key=score)

    def recommend_params_b(self, profile: ProfileName) -> float:
        return self.specs[profile].max_recommended_model_params_b
