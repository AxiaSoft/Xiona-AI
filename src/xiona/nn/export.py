"""Model export & quantization: ONNX graph export, ORT dynamic INT8, PyTorch dynamic INT8."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from .model import XionaTransformer


class _OnnxExportWrapper(nn.Module):
    """Static-shape prefill wrapper (no KV-cache object) for portable ONNX export."""

    def __init__(self, model: XionaTransformer) -> None:
        super().__init__()
        self.model = model
        for layer in self.model.layers:
            layer.attn.export_causal = True

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)["logits"]


def export_to_onnx(
    model_dir: Path,
    output_path: Path | None = None,
    opset: int = 17,
) -> dict[str, Any]:
    model = XionaTransformer.load_checkpoint(model_dir, device="cpu")
    wrapper = _OnnxExportWrapper(model).eval()
    output_path = output_path or (model_dir / "model.onnx")
    seq_len = min(64, model.cfg.max_seq_len)
    dummy = torch.randint(0, model.cfg.vocab_size, (1, seq_len), dtype=torch.long)
    t0 = time.perf_counter()
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(output_path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq_len"}, "logits": {0: "batch", 1: "seq_len"}},
        opset_version=opset,
        dynamo=False,
    )
    elapsed = time.perf_counter() - t0
    size_bytes = output_path.stat().st_size

    # Validate exported graph numerically against PyTorch.
    import onnxruntime as ort
    import numpy as np

    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        ref = wrapper(dummy).numpy()
    got = sess.run(["logits"], {"input_ids": dummy.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(ref - got)))
    return {
        "onnx_path": str(output_path),
        "size_bytes": size_bytes,
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "export_seconds": round(elapsed, 3),
        "opset": opset,
        "numerical_max_abs_diff_vs_torch": round(max_abs_diff, 6),
    }


def quantize_onnx_int8(onnx_path: Path, output_path: Path | None = None) -> dict[str, Any]:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    output_path = output_path or onnx_path.with_name(onnx_path.stem + ".int8.onnx")
    t0 = time.perf_counter()
    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(output_path),
        weight_type=QuantType.QInt8,
    )
    elapsed = time.perf_counter() - t0
    orig = onnx_path.stat().st_size
    quant = output_path.stat().st_size
    return {
        "int8_onnx_path": str(output_path),
        "original_bytes": orig,
        "quantized_bytes": quant,
        "compression_ratio": round(orig / max(quant, 1), 3),
        "quantize_seconds": round(elapsed, 3),
        "scheme": "onnxruntime.dynamic.QInt8 (MatMul/Gemm weights)",
    }


def quantize_torch_int8(model_dir: Path, output_dir: Path | None = None) -> dict[str, Any]:
    """Dynamic INT8 quantization of Linear layers for CPU inference (x86 VNNI / FBGEMM)."""
    model = XionaTransformer.load_checkpoint(model_dir, device="cpu")
    t0 = time.perf_counter()
    # Exclude lm_head if tied to embeddings (dynamic quant breaks weight tying on nn.Embedding).
    qmodel = torch.ao.quantization.quantize_dynamic(
        model, {nn.Linear}, dtype=torch.qint8, inplace=False
    )
    output_dir = output_dir or (model_dir.parent / f"{model_dir.name}-int8")
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model_state": qmodel.state_dict(), "quantization": "torch.dynamic.qint8"},
        output_dir / "model_int8.pt",
    )
    (output_dir / "config.json").write_text(model.cfg.model_dump_json(indent=2), encoding="utf-8")
    manifest_src = model_dir / "xiona_model.json"
    if manifest_src.is_file():
        manifest = json.loads(manifest_src.read_text("utf-8"))
        manifest["quantization"] = "INT8_DYNAMIC"
        manifest["base_artifact"] = str(model_dir)
        (output_dir / "xiona_model.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    tok_src = model_dir / "tokenizer.json"
    if tok_src.is_file():
        (output_dir / "tokenizer.json").write_bytes(tok_src.read_bytes())
    elapsed = time.perf_counter() - t0
    size = (output_dir / "model_int8.pt").stat().st_size
    return {
        "int8_torch_dir": str(output_dir),
        "size_bytes": size,
        "size_mb": round(size / (1024 * 1024), 3),
        "quantize_seconds": round(elapsed, 3),
        "scheme": "torch.ao.quantization.dynamic.qint8",
    }
