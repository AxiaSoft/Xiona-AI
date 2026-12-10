from __future__ import annotations

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
onnxruntime = pytest.importorskip("onnxruntime")

from xiona.nn import (
    TrainingConfig,
    XionaTokenizer,
    XionaTransformer,
    XionaTransformerConfig,
    export_to_onnx,
    inject_lora,
    merge_and_strip_lora,
    quantize_onnx_int8,
    train_xiona_model,
)

CORPUS = [
    "Hello, XIONA runs locally on CPU.",
    "سلام، زینا به صورت محلی روی پردازنده اجرا می‌شود.",
    "مرحبا، يعمل زيونا محلياً على المعالج.",
    "Hallo, XIONA läuft lokal auf dem Prozessor.",
    "你好，XIONA 在本地处理器上运行。",
]


def test_multilingual_bpe_roundtrip(tmp_path: Path):
    tok, stats = XionaTokenizer.train(CORPUS * 4, vocab_size=600, min_frequency=1, output_dir=tmp_path / "tok")
    reloaded = XionaTokenizer.load(tmp_path / "tok")
    samples = CORPUS + ["Emoji & symbols: ✅ ∑ ∫ → 🚀"]
    for s in samples:
        ids = reloaded.encode(s, add_special=False)
        assert reloaded.decode(ids) == s
    assert stats.vocab_size <= 600


def test_random_init_loss_near_uniform_and_gradients_flow():
    cfg = XionaTransformerConfig(
        vocab_size=300, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32
    )
    model = XionaTransformer(cfg)
    x = torch.randint(4, 300, (2, 16))
    out = model(x, targets=x)
    assert out["logits"].shape == (2, 16, 300)
    assert abs(out["loss"].item() - math.log(300)) < 0.8
    out["loss"].backward()
    assert model.layers[0].attn.q_proj.weight.grad is not None
    assert torch.isfinite(model.layers[0].attn.q_proj.weight.grad).all()


def test_lora_freezes_base_and_merges_exactly(tmp_path: Path):
    cfg = XionaTransformerConfig(
        vocab_size=100, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=32
    )
    model = XionaTransformer(cfg)
    info = inject_lora(model, rank=4, alpha=8.0)
    assert 0 < info["trainable_fraction"] < 0.2
    x = torch.randint(0, 100, (1, 8))
    model.eval()
    with torch.inference_mode():
        base_logits = model(x)["logits"].clone()
    # Force non-zero LoRA B so delta is active
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m, "lora_B"):
                m.lora_B.normal_(0, 0.1)
    with torch.inference_mode():
        adapted = model(x)["logits"].clone()
    assert not torch.allclose(base_logits, adapted)
    merge_and_strip_lora(model)
    with torch.inference_mode():
        merged = model(x)["logits"].clone()
    assert torch.allclose(adapted, merged, atol=1e-5)
    ckpt_dir = tmp_path / "merged_ckpt"
    model.save_checkpoint(ckpt_dir)
    reloaded = XionaTransformer.load_checkpoint(ckpt_dir)
    with torch.inference_mode():
        reloaded_logits = reloaded(x)["logits"].clone()
    assert torch.allclose(merged, reloaded_logits, atol=1e-5)


def test_from_scratch_training_checkpoint_and_onnx_int8(tmp_path: Path):
    pairs = [
        "<|im_start|>user\nWhat is XIONA?<|im_end|>\n<|im_start|>assistant\nXIONA is a local AI.<|im_end|>",
        "<|im_start|>user\nWhere does XIONA run?<|im_end|>\n<|im_start|>assistant\nXIONA runs on your own CPU.<|im_end|>",
        "<|im_start|>user\nزینا چیست؟<|im_end|>\n<|im_start|>assistant\nزینا یک هوش مصنوعی محلی است.<|im_end|>",
    ] * 20
    tok, _ = XionaTokenizer.train(pairs, vocab_size=512, min_frequency=1)
    cfg = TrainingConfig(
        steps=60, batch_size=4, seq_len=32, learning_rate=3e-3, warmup_steps=6,
        eval_interval=20, eval_batches=4, threads=1,
        model_arch={"d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "d_ff": 128, "max_seq_len": 64},
    )
    summary = train_xiona_model(pairs[:48], pairs[48:], tok, cfg, tmp_path / "run", dataset_version="test-ds")
    assert summary["provenance"] == "XIONA_FROM_SCRATCH"
    assert summary["metrics_after"]["val_loss"] < summary["metrics_before"]["val_loss"] - 0.8

    export_dir = Path(summary["export_dir"])
    model = XionaTransformer.load_checkpoint(export_dir)
    prompt = torch.tensor([[tok.bos_id] + tok.encode("<|im_start|>user\nWhat is XIONA?<|im_end|>\n<|im_start|>assistant\n")])
    greedy = list(model.generate(prompt, max_new_tokens=14, temperature=0.0, stop_token_ids=[tok.im_end_id]))
    decoded = tok.decode(greedy)
    assert "XIONA" in decoded

    onnx_info = export_to_onnx(export_dir)
    assert onnx_info["numerical_max_abs_diff_vs_torch"] < 1e-4
    q_info = quantize_onnx_int8(Path(onnx_info["onnx_path"]))
    assert q_info["quantized_bytes"] < q_info["original_bytes"]
    sess = onnxruntime.InferenceSession(q_info["int8_onnx_path"], providers=["CPUExecutionProvider"])
    out = sess.run(["logits"], {"input_ids": prompt.numpy()})[0]
    assert out.shape == (1, prompt.shape[1], tok.vocab_size)


def test_corrupted_checkpoint_missing_tensors_raises(tmp_path: Path):
    import json
    from safetensors.torch import save_file

    cfg = XionaTransformerConfig(
        vocab_size=50, d_model=32, n_layers=1, n_heads=4, n_kv_heads=2, d_ff=64, max_seq_len=16
    )
    (tmp_path / "config.json").write_text(cfg.model_dump_json())
    save_file({"tok_embeddings.weight": torch.zeros(50, 32)}, str(tmp_path / "model.safetensors"))
    with pytest.raises(ValueError, match="Checkpoint state mismatch"):
        XionaTransformer.load_checkpoint(tmp_path)
