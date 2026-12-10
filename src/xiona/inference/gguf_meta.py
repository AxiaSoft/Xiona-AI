"""Zero-dependency GGUF v2/v3 header reader (reads metadata KV pairs without mmap-loading tensors)."""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

# GGUF metadata value types (gguf.h)
_VAL_FMT = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

GGUF_FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M",
    16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS", 23: "IQ4_XS",
}


def _read_str(fh) -> str:
    (n,) = struct.unpack("<Q", fh.read(8))
    if n > 64 * 1024 * 1024:
        raise ValueError("Corrupt GGUF string length")
    return fh.read(n).decode("utf-8", errors="replace")


def _read_value(fh, vtype: int) -> Any:
    if vtype == 8:  # STRING
        return _read_str(fh)
    if vtype == 9:  # ARRAY
        (elem_type,) = struct.unpack("<I", fh.read(4))
        (count,) = struct.unpack("<Q", fh.read(8))
        # Token lists can hold 150k strings — skip bulk arrays we don't need if huge.
        if count > 4096 and elem_type == 8:
            # Still must advance stream correctly if someone reads past it; we stop after chat_template.
            return [f"<skipped {count} strings>"]
        return [_read_value(fh, elem_type) for _ in range(count)]
    fmt, size = _VAL_FMT[vtype]
    return struct.unpack(fmt, fh.read(size))[0]


def read_gguf_metadata(path: Path, max_kv: int = 200) -> dict[str, Any]:
    with path.open("rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        version, _n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")
        meta: dict[str, Any] = {"gguf.version": version}
        for _ in range(min(n_kv, max_kv)):
            key = _read_str(fh)
            (vtype,) = struct.unpack("<I", fh.read(4))
            meta[key] = _read_value(fh, vtype)
            if key == "tokenizer.chat_template":
                # Everything we need for model management appears before token arrays.
                break
        return meta


def summarize_gguf(meta: dict[str, Any], size_bytes: int) -> dict[str, Any]:
    arch = meta.get("general.architecture", "unknown")
    ctx = meta.get(f"{arch}.context_length")
    embd = meta.get(f"{arch}.embedding_length")
    blocks = meta.get(f"{arch}.block_count")
    ftype = meta.get("general.file_type")
    quant = GGUF_FILE_TYPES.get(ftype, f"FT_{ftype}" if ftype is not None else "unknown")
    # KV cache RAM estimate: 2 (K,V) * blocks * ctx_used * embd * 2 bytes (f16 KV)
    kv_per_token_kb = (2 * (blocks or 0) * (embd or 0) * 2) / 1024.0
    return {
        "name": meta.get("general.name", arch),
        "architecture": arch,
        "quantization": quant,
        "native_context_length": ctx,
        "embedding_length": embd,
        "block_count": blocks,
        "size_bytes": size_bytes,
        "params_b": round(size_bytes / (1024**3) / _bytes_per_param_factor(quant), 3)
        if quant != "unknown"
        else None,
        "kv_cache_mb_at_2048": round(kv_per_token_kb * 2048 / 1024.0, 1),
        "has_chat_template": bool(meta.get("tokenizer.chat_template")),
    }


def _bytes_per_param_factor(quant: str) -> float:
    if quant.startswith("Q4"):
        return 0.58
    if quant.startswith("Q5"):
        return 0.70
    if quant.startswith("Q6"):
        return 0.82
    if quant.startswith("Q8"):
        return 1.06
    if quant.startswith("Q3"):
        return 0.45
    if quant.startswith("Q2"):
        return 0.35
    if quant == "F16":
        return 2.0
    if quant == "F32":
        return 4.0
    return 0.6
