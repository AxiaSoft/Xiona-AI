"""Real hardware probing: CPU ISA, cores, cgroup-aware RAM, swap, and accelerators."""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import psutil
from pydantic import BaseModel, Field

MB = 1024 * 1024
GB = 1024 * MB


class CPUInfo(BaseModel):
    arch: str
    vendor: str = "unknown"
    brand: str = "unknown"
    logical_cores: int
    physical_cores: int
    effective_cores: float
    flags: list[str] = Field(default_factory=list)
    simd_level: str = "baseline"
    supports_avx: bool = False
    supports_avx2: bool = False
    supports_avx512: bool = False
    supports_vnni: bool = False
    supports_neon: bool = False
    supports_f16c: bool = False
    supports_fma: bool = False
    l3_cache_mb: float | None = None


class MemoryInfo(BaseModel):
    total_mb: float
    available_mb: float
    used_mb: float
    host_total_mb: float
    cgroup_limit_mb: float | None = None
    swap_total_mb: float
    swap_free_mb: float
    available_ratio: float


class GPUInfo(BaseModel):
    name: str
    vendor: str
    vram_total_mb: float | None = None
    vram_free_mb: float | None = None
    backend: str = "unknown"


class HardwareSnapshot(BaseModel):
    platform: str
    os_release: str
    python: str
    cpu: CPUInfo
    memory: MemoryInfo
    gpus: list[GPUInfo] = Field(default_factory=list)
    process_rss_mb: float = 0.0


def _read_cgroup_memory() -> tuple[int | None, int | None]:
    """Return (limit_bytes, usage_bytes) from cgroup v2 or v1 if present."""
    v2_base = Path("/sys/fs/cgroup")
    try:
        max_file = v2_base / "memory.max"
        cur_file = v2_base / "memory.current"
        if max_file.is_file():
            raw = max_file.read_text().strip()
            limit = None if raw == "max" else int(raw)
            usage = int(cur_file.read_text().strip()) if cur_file.is_file() else None
            if limit and limit > 0 and limit < (1 << 60):
                return limit, usage
        # cgroup v1
        v1_limit = v2_base / "memory" / "memory.limit_in_bytes"
        v1_usage = v2_base / "memory" / "memory.usage_in_bytes"
        if v1_limit.is_file():
            limit = int(v1_limit.read_text().strip())
            if 0 < limit < (1 << 60):
                usage = int(v1_usage.read_text().strip()) if v1_usage.is_file() else None
                return limit, usage
    except (OSError, ValueError):
        pass
    return None, None


def _read_cgroup_cpu_quota() -> float | None:
    try:
        cpu_max = Path("/sys/fs/cgroup/cpu.max")
        if cpu_max.is_file():
            quota_s, period_s = cpu_max.read_text().split()
            if quota_s != "max":
                return max(0.1, int(quota_s) / int(period_s))
        v1_q = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        v1_p = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if v1_q.is_file() and v1_p.is_file():
            q, p = int(v1_q.read_text().strip()), int(v1_p.read_text().strip())
            if q > 0 and p > 0:
                return max(0.1, q / p)
    except (OSError, ValueError):
        pass
    try:
        affinity = os.sched_getaffinity(0)
        if affinity:
            return float(len(affinity))
    except (AttributeError, OSError):
        pass
    return None


def _parse_proc_cpuinfo() -> dict[str, Any]:
    info: dict[str, Any] = {"flags": set(), "physical_ids": set(), "core_ids": set()}
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return info
    for block in text.strip().split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                fields[k.strip().lower()] = v.strip()
        if "model name" in fields:
            info.setdefault("brand", fields["model name"])
        if "vendor_id" in fields:
            info.setdefault("vendor", fields["vendor_id"])
        if "hardware" in fields:
            info.setdefault("brand", fields["hardware"])
        raw_flags = fields.get("flags") or fields.get("features") or ""
        info["flags"].update(raw_flags.lower().split())
        if "physical id" in fields and "core id" in fields:
            info["physical_ids"].add(fields["physical id"])
            info["core_ids"].add((fields["physical id"], fields["core id"]))
        if "cache size" in fields and "l3_cache_kb" not in info:
            m = re.match(r"([\d.]+)\s*KB", fields["cache size"], re.I)
            if m:
                info["l3_cache_kb"] = float(m.group(1))
    return info


def detect_cpu() -> CPUInfo:
    arch = platform.machine().lower()
    proc = _parse_proc_cpuinfo()
    flags: set[str] = set(proc.get("flags", set()))
    logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or len(proc.get("core_ids", set())) or logical
    quota = _read_cgroup_cpu_quota()
    effective = min(float(logical), quota) if quota else float(logical)

    avx = "avx" in flags
    avx2 = "avx2" in flags
    avx512 = "avx512f" in flags
    vnni = "avx512_vnni" in flags or "avx_vnni" in flags or "vnni" in flags
    neon = "neon" in flags or "asimd" in flags

    if avx512:
        simd = "avx512_vnni" if vnni else "avx512"
    elif avx2:
        simd = "avx2"
    elif avx:
        simd = "avx"
    elif neon:
        simd = "neon"
    elif "sse4_2" in flags:
        simd = "sse4_2"
    else:
        simd = "baseline"

    l3_kb = proc.get("l3_cache_kb")
    if l3_kb is None and shutil.which("lscpu"):
        try:
            out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=3).stdout
            m = re.search(r"L3 cache:\s+([\d.]+)\s*(KiB|MiB|GiB)", out)
            if m:
                mult = {"KiB": 1, "MiB": 1024, "GiB": 1024 * 1024}[m.group(2)]
                l3_kb = float(m.group(1)) * mult
        except Exception:
            pass

    return CPUInfo(
        arch=arch,
        vendor=proc.get("vendor", "unknown"),
        brand=proc.get("brand", platform.processor() or "unknown"),
        logical_cores=logical,
        physical_cores=max(1, min(physical, logical)),
        effective_cores=effective,
        flags=sorted(flags),
        simd_level=simd,
        supports_avx=avx,
        supports_avx2=avx2,
        supports_avx512=avx512,
        supports_vnni=vnni,
        supports_neon=neon,
        supports_f16c="f16c" in flags,
        supports_fma="fma" in flags,
        l3_cache_mb=round(l3_kb / 1024, 2) if l3_kb else None,
    )


def detect_memory() -> MemoryInfo:
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    host_total = float(vm.total)
    host_avail = float(vm.available)
    cg_limit, cg_usage = _read_cgroup_memory()

    if cg_limit is not None:
        total = min(host_total, float(cg_limit))
        # Inside a cgroup, reclaimable page cache makes vm.available higher than strict limit-usage;
        # use the conservative bound so we never trigger the OOM killer.
        if cg_usage is not None:
            bound = max(64 * MB, float(cg_limit) - float(cg_usage) + min(host_avail * 0.25, 256 * MB))
            available = min(host_avail, bound)
        else:
            available = min(host_avail, total * 0.8)
    else:
        total = host_total
        available = host_avail

    return MemoryInfo(
        total_mb=round(total / MB, 1),
        available_mb=round(available / MB, 1),
        used_mb=round(max(0.0, total - available) / MB, 1),
        host_total_mb=round(host_total / MB, 1),
        cgroup_limit_mb=round(cg_limit / MB, 1) if cg_limit else None,
        swap_total_mb=round(swap.total / MB, 1),
        swap_free_mb=round(swap.free / MB, 1),
        available_ratio=round(available / max(total, 1.0), 4),
    )


def detect_gpus() -> list[GPUInfo]:
    """Probe accelerators WITHOUT importing PyTorch on CPU-only hosts (saves ~200 MB baseline RSS)."""
    gpus: list[GPUInfo] = []
    if platform.system() == "Darwin" and platform.machine().lower() == "arm64":
        vm = psutil.virtual_memory()
        return [
            GPUInfo(
                name="Apple Silicon (unified memory / Metal)",
                vendor="Apple",
                vram_total_mb=round(vm.total / MB, 1),
                vram_free_mb=round(vm.available / MB, 1),
                backend="metal",
            )
        ]

    has_nvidia_dev = Path("/dev/nvidiactl").exists() or Path("/proc/driver/nvidia/gpus").exists()
    if has_nvidia_dev and not shutil.which("nvidia-smi"):
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    free_b, total_b = (None, None)
                    try:
                        free_b, total_b = torch.cuda.mem_get_info(i)
                    except Exception:
                        total_b = props.total_memory
                    gpus.append(
                        GPUInfo(
                            name=props.name,
                            vendor="NVIDIA",
                            vram_total_mb=round((total_b or props.total_memory) / MB, 1),
                            vram_free_mb=round(free_b / MB, 1) if free_b is not None else None,
                            backend="cuda",
                        )
                    )
                return gpus
        except ImportError:
            pass

    if shutil.which("nvidia-smi") and (has_nvidia_dev or platform.system() == "Windows"):
        try:
            out = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
            ).stdout
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 3:
                    gpus.append(
                        GPUInfo(
                            name=parts[0],
                            vendor="NVIDIA",
                            vram_total_mb=float(parts[1]),
                            vram_free_mb=float(parts[2]),
                            backend="cuda",
                        )
                    )
        except Exception:
            pass
    return gpus


def detect_hardware() -> HardwareSnapshot:
    proc = psutil.Process(os.getpid())
    return HardwareSnapshot(
        platform=platform.system(),
        os_release=platform.release(),
        python=platform.python_version(),
        cpu=detect_cpu(),
        memory=detect_memory(),
        gpus=detect_gpus(),
        process_rss_mb=round(proc.memory_info().rss / MB, 1),
    )
