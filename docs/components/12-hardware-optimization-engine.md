# 12 — Hardware Optimization Engine

**Source:** `src/xiona/hardware/{detector,profiles,monitor}.py`, `configs/profiles.yaml`
**Primary class:** `HardwareOptimizationEngine(XionaComponent)`
**Status:** ✅ Available

## Responsibility
Continuously probes CPU, SIMD ISA, cgroup/affinity CPU limits, RAM/swap pressure, and GPUs; automatically selects and adapts execution Profiles A/B/C; gates memory allocations; and supplies per-model runtime options.

## Public Interface
```python
hw = HardwareOptimizationEngine(settings)
snap: HardwareSnapshot = hw.refresh()             # lightweight psutil/cgroup probe (~ms)
full: HardwareSnapshot = hw.full_probe()          # includes CPU brand/flags + lazy GPU probe
ok, reason = hw.can_allocate(estimated_mb: float) -> tuple[bool, str]
opts = hw.runtime_options() -> dict               # n_ctx, n_threads, n_batch, n_gpu_layers, max_new_tokens
hw.active_profile: ActiveProfile                  # spec, effective_n_ctx, effective_threads, pressure_level, degraded
```

## Probing Details (`detector.py`)
- **CPU:** architecture, brand (`/proc/cpuinfo`), physical & logical cores (`psutil`), cgroup v1/v2 `cpu.max` quotas and `os.sched_getaffinity` → `effective_cores`, SIMD level (`avx512_vnni` > `avx512` > `avx2` > `avx` > `sse4_2` > `neon` > baseline) from `/proc/cpuinfo` flags.
- **Memory:** `psutil.virtual_memory()` cross-checked against cgroup v2 `memory.max` / `memory.current` (container-aware `host_total_mb`), swap totals, and current process RSS.
- **GPU:** NVML / `nvidia-smi` probing without importing `torch` at startup on CPU hosts. (`import torch` adds ~200+ MB RSS; avoiding it kept XIONA's lean baseline at **82.5 MB**.)

## Profile Selection (`ProfileSelector`)
- **Profile A (`low_end`):** default floor (≥ 512 MB available RAM, ≥ 1 GB total). `n_ctx=2048`, `n_batch=128`, `parallel_slots=1`, `memory_budget_fraction=0.62`, image gen off.
- **Profile B (`standard`):** ≥ 8 GB available RAM and ≥ 6 effective cores. `n_ctx=4096`, larger batches, optional local image gen.
- **Profile C (`high_performance`):** ≥ 24 GB available RAM, ≥ 8 physical cores, and a GPU with ≥ 8 GB VRAM. `n_ctx=8192`, `gpu_layers=-1`, parallel slots, high-res image gen.
- Manual override: `XIONA_PROFILE=standard|low_end|high_performance` or `POST /api/v1/system/profile`.

## Dynamic Adaptation & Resource Allocation
- **Memory watchdog:** `refresh()` recomputes `available_ratio`:
  - `warn` pressure → degrades `effective_n_ctx` (e.g. 4096 → 2048) and lowers max output tokens.
  - `critical` pressure → degrades `effective_n_ctx` to 1024 to keep the process alive rather than triggering the Linux OOM killer.
- **Allocation gate:**
  `allowed = estimated_mb <= min(available_mb * memory_budget_fraction, available_mb - 192 MB)`.
- **Quantization ranking:** `rank_quantizations(profile, available_quants)` prioritizes `Q4_K_M`/`Q4_0` on Profile A, `Q4_K_M`/`Q5_K_M`/`Q8_0` on B, `Q8_0`/`Q5_K_M`/`F16` on C.
- **Thread calibration:** uses `min(logical_cores, int(effective_cores * thread_fraction))`. Validated empirically via alternating trials on this 1P/2L host: 2 threads = **1.76×** faster steady-state GGUF decode than 1 thread.

## Tests
`tests/test_hardware.py` (5 tests) covering real probe invariants, all three profile tiers, GPU-less 64 GB edge case, warn/critical degradation, override, quantization ranking, and allocation gate.
