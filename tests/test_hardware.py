from __future__ import annotations

from xiona.contracts import ProfileName
from xiona.hardware.detector import CPUInfo, HardwareSnapshot, MemoryInfo, detect_hardware


def make_snapshot(
    total_mb: float,
    avail_mb: float,
    cores: int = 4,
    physical: int = 4,
    gpu: bool = False,
) -> HardwareSnapshot:
    from xiona.hardware.detector import GPUInfo

    return HardwareSnapshot(
        platform="Linux",
        os_release="test",
        python="3.13",
        cpu=CPUInfo(
            arch="x86_64", brand="TestCPU", logical_cores=cores, physical_cores=physical,
            effective_cores=float(cores), simd_level="avx2", supports_avx=True, supports_avx2=True,
        ),
        memory=MemoryInfo(
            total_mb=total_mb, available_mb=avail_mb, used_mb=total_mb - avail_mb,
            host_total_mb=total_mb, swap_total_mb=0.0, swap_free_mb=0.0,
            available_ratio=avail_mb / total_mb,
        ),
        gpus=[GPUInfo(name="TestGPU", vendor="NVIDIA", vram_total_mb=16384, backend="cuda")] if gpu else [],
    )


def test_real_hardware_probe_is_consistent():
    snap = detect_hardware()
    assert snap.cpu.logical_cores >= 1
    assert 1 <= snap.cpu.physical_cores <= snap.cpu.logical_cores
    assert snap.memory.total_mb > 0
    assert 0 < snap.memory.available_ratio <= 1.0
    assert snap.process_rss_mb > 10


def test_auto_profile_selection_low_standard_high(hardware):
    sel = hardware.selector
    low = sel.select(make_snapshot(2048, 1500, cores=2, physical=1))
    assert low.spec.name == ProfileName.LOW_END
    assert low.effective_n_ctx <= 2048
    assert low.effective_threads == 2

    std = sel.select(make_snapshot(16384, 14000, cores=8, physical=8))
    assert std.spec.name == ProfileName.STANDARD
    assert std.effective_n_ctx == 4096

    high = sel.select(make_snapshot(65536, 60000, cores=16, physical=16, gpu=True))
    assert high.spec.name == ProfileName.HIGH_PERFORMANCE
    assert high.gpu_layers == -1

    # 64 GB RAM but only 4 cores and no GPU -> standard, not high_performance
    no_gpu = sel.select(make_snapshot(65536, 60000, cores=4, physical=4, gpu=False))
    assert no_gpu.spec.name == ProfileName.STANDARD


def test_memory_pressure_degrades_context(hardware):
    sel = hardware.selector
    warn = sel.select(make_snapshot(16384, 3000, cores=8, physical=8))
    assert warn.pressure_level == "warn"
    assert warn.degraded
    assert warn.effective_n_ctx == 2048

    crit = sel.select(make_snapshot(16384, 1000, cores=8, physical=8))
    assert crit.pressure_level == "critical"
    assert crit.effective_n_ctx == 1024


def test_forced_profile_override(hardware):
    forced = hardware.selector.select(make_snapshot(2048, 1500), override="standard")
    assert forced.spec.name == ProfileName.STANDARD
    assert not forced.auto_selected


def test_quantization_ranking_and_allocation_gate(hardware):
    ranked = hardware.selector.rank_quantizations(
        ProfileName.LOW_END, ["F16", "Q8_0", "Q5_K_M", "Q4_K_M"]
    )
    assert ranked[0] == "Q4_K_M"
    hardware.refresh()
    ok, _ = hardware.can_allocate(64.0)
    assert ok
    ok_big, reason = hardware.can_allocate(999_999.0)
    assert not ok_big
    assert "exceeds safe RAM budget" in reason
