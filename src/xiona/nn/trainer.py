"""Real training & fine-tuning pipeline for XIONA-native Transformer models.

Supports:
- Training from random initialization (provenance=XIONA_FROM_SCRATCH)
- Full fine-tuning or LoRA fine-tuning of an existing XIONA checkpoint (provenance=XIONA_FINE_TUNED)
- Held-out validation loss / perplexity before & after training
- Content-addressed dataset lineage + best-checkpoint selection by validation loss
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from pydantic import BaseModel, Field

from .lora import inject_lora, merge_and_strip_lora
from .model import XionaTransformer, XionaTransformerConfig
from .tokenizer import XionaTokenizer


class TrainingConfig(BaseModel):
    mode: str = Field(default="from_scratch", pattern="^(from_scratch|full_finetune|lora)$")
    model_arch: dict[str, Any] = Field(
        default_factory=lambda: {
            "d_model": 128,
            "n_layers": 4,
            "n_heads": 4,
            "n_kv_heads": 2,
            "d_ff": 352,
            "max_seq_len": 256,
            "dropout": 0.0,
            "tie_embeddings": True,
        }
    )
    base_checkpoint: Path | None = None
    steps: int = Field(default=200, ge=1, le=1_000_000)
    batch_size: int = Field(default=8, ge=1, le=256)
    seq_len: int = Field(default=128, ge=8, le=4096)
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    grad_accum: int = 1
    eval_interval: int = 50
    eval_batches: int = 8
    seed: int = 42
    device: str = "cpu"
    lora_rank: int = 8
    lora_alpha: float = 16.0
    threads: int = 1


class PackedTokenStream:
    """Contiguous BOS/EOS-delimited token stream with non-overlapping held-out evaluation windows."""

    def __init__(self, token_ids: list[int]) -> None:
        if len(token_ids) < 9:
            raise ValueError("Tokenized corpus is too small (< 9 tokens) to train.")
        self.data = np.asarray(token_ids, dtype=np.int64)

    def random_batch(
        self, batch_size: int, seq_len: int, rng: np.random.Generator, device: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_starts = len(self.data) - seq_len
        if n_starts <= 0:
            raise ValueError(f"Corpus ({len(self.data)} tokens) shorter than seq_len={seq_len} + 1")
        starts = rng.integers(0, n_starts, size=batch_size)
        x = np.stack([self.data[s : s + seq_len] for s in starts])
        y = np.stack([self.data[s + 1 : s + seq_len + 1] for s in starts])
        return (
            torch.from_numpy(x).to(device=device, dtype=torch.long),
            torch.from_numpy(y).to(device=device, dtype=torch.long),
        )

    def sequential_batches(
        self, seq_len: int, max_batches: int, device: str
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        n = min(max_batches, (len(self.data) - 1) // seq_len)
        out = []
        for i in range(n):
            s = i * seq_len
            x = self.data[s : s + seq_len]
            y = self.data[s + 1 : s + seq_len + 1]
            out.append(
                (
                    torch.from_numpy(x[None, :]).to(device=device, dtype=torch.long),
                    torch.from_numpy(y[None, :]).to(device=device, dtype=torch.long),
                )
            )
        return out


def tokenize_corpus(
    texts: list[str], tokenizer: XionaTokenizer
) -> list[int]:
    ids: list[int] = []
    for t in texts:
        t = t.strip()
        if not t:
            continue
        ids.append(tokenizer.bos_id)
        ids.extend(tokenizer.encode(t, add_special=False))
        ids.append(tokenizer.eos_id)
    return ids


@torch.inference_mode()
def evaluate_stream(
    model: XionaTransformer, stream: PackedTokenStream, seq_len: int, max_batches: int, device: str
) -> dict[str, float]:
    model.eval()
    batches = stream.sequential_batches(seq_len, max_batches, device)
    if not batches:
        return {"val_loss": float("nan"), "val_perplexity": float("nan"), "evaluated_tokens": 0}
    losses: list[float] = []
    tokens = 0
    for x, y in batches:
        out = model(x, targets=y)
        losses.append(float(out["loss"].item()))
        tokens += y.numel()
    mean_loss = float(np.mean(losses))
    ppl = float(math.exp(min(mean_loss, 20.0)))
    return {
        "val_loss": round(mean_loss, 5),
        "val_perplexity": round(ppl, 4),
        "evaluated_tokens": tokens,
    }


def _lr_at(step: int, cfg: TrainingConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    progress = min(1.0, max(0.0, progress))
    coeff = cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return cfg.learning_rate * coeff


def train_xiona_model(
    train_texts: list[str],
    val_texts: list[str],
    tokenizer: XionaTokenizer,
    cfg: TrainingConfig,
    output_dir: Path,
    dataset_version: str | None = None,
    dataset_sha256: str | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_event: Any | None = None,
    model_family_id: str | None = None,
    product_version: str | None = None,
    dataset_rights_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    if cfg.device == "cpu":
        torch.set_num_threads(max(1, cfg.threads))

    requested_seq_len = cfg.seq_len
    train_ids = tokenize_corpus(train_texts, tokenizer)
    val_is_holdout = bool(val_texts)
    val_ids = tokenize_corpus(val_texts, tokenizer) if val_is_holdout else []
    min_split_tokens = min(len(train_ids), len(val_ids)) if val_is_holdout else len(train_ids)
    if min_split_tokens < 9:
        raise ValueError(
            f"Tokenized split too small ({min_split_tokens} tokens); need at least 9 tokens per split."
        )
    # Adapt sequence length to small personal datasets instead of failing or leaking train into val.
    eff_seq_len = min(requested_seq_len, max(8, min_split_tokens - 1))
    cfg = cfg.model_copy(update={"seq_len": eff_seq_len})
    train_stream = PackedTokenStream(train_ids)
    # When no separate validation split exists, evaluate on train ONLY as a diagnostic and mark
    # val_is_holdout=False so the promotion gate refuses to treat train memorization as validation gain.
    val_stream = PackedTokenStream(val_ids if val_is_holdout else train_ids)

    lora_info: dict[str, Any] | None = None
    base_model_id: str | None = None
    if cfg.mode == "from_scratch":
        arch = {**cfg.model_arch, "vocab_size": tokenizer.vocab_size}
        mcfg = XionaTransformerConfig(
            **arch,
            pad_token_id=tokenizer.pad_id,
            bos_token_id=tokenizer.bos_id,
            eos_token_id=tokenizer.eos_id,
        )
        model = XionaTransformer(mcfg).to(cfg.device)
        provenance = "XIONA_FROM_SCRATCH"
        random_init_loss = math.log(tokenizer.vocab_size)
    else:
        if cfg.base_checkpoint is None:
            raise ValueError(f"{cfg.mode} requires base_checkpoint")
        model = XionaTransformer.load_checkpoint(cfg.base_checkpoint, device=cfg.device)
        manifest_path = cfg.base_checkpoint / "xiona_model.json"
        if manifest_path.is_file():
            base_model_id = json.loads(manifest_path.read_text("utf-8")).get("model_id")
        if cfg.mode == "lora":
            lora_info = inject_lora(model, rank=cfg.lora_rank, alpha=cfg.lora_alpha)
        provenance = "XIONA_FINE_TUNED"
        random_init_loss = None

    metrics_before = evaluate_stream(model, val_stream, cfg.seq_len, cfg.eval_batches, cfg.device)

    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.learning_rate,
        betas=(0.9, 0.95),
        eps=1e-8,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_val = metrics_before["val_loss"] if cfg.mode != "from_scratch" else float("inf")
    t0 = time.perf_counter()
    tokens_processed = 0
    cancelled = False
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for step in range(cfg.steps):
        if stop_event is not None and stop_event.is_set():
            cancelled = True
            break
        lr = _lr_at(step, cfg)
        for g in optimizer.param_groups:
            g["lr"] = lr
        step_loss = 0.0
        for _ in range(cfg.grad_accum):
            x, y = train_stream.random_batch(cfg.batch_size, cfg.seq_len, rng, cfg.device)
            out = model(x, targets=y)
            loss = out["loss"] / cfg.grad_accum
            loss.backward()
            step_loss += float(loss.item())
            tokens_processed += x.numel()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        is_last = step + 1 == cfg.steps
        if (step + 1) % cfg.eval_interval == 0 or is_last or step == 0:
            val_metrics = evaluate_stream(model, val_stream, cfg.seq_len, cfg.eval_batches, cfg.device)
            elapsed = time.perf_counter() - t0
            point = {
                "step": step + 1,
                "train_loss": round(step_loss, 5),
                "val_loss": val_metrics["val_loss"],
                "val_perplexity": val_metrics["val_perplexity"],
                "lr": round(lr, 8),
                "grad_norm": round(grad_norm, 4),
                "elapsed_s": round(elapsed, 3),
                "tokens_per_second": round(tokens_processed / max(elapsed, 1e-6), 1),
            }
            history.append(point)
            if progress_callback:
                progress_callback(point)
            if val_metrics["val_loss"] < best_val:
                best_val = val_metrics["val_loss"]
                torch.save(
                    {
                        "step": step + 1,
                        "val_loss": best_val,
                        "model_state": model.state_dict(),
                        "config": model.cfg.model_dump(),
                    },
                    ckpt_dir / "best.pt",
                )
            model.train()

    elapsed = time.perf_counter() - t0
    # Restore best validation checkpoint (early-stopping / checkpoint selection).
    best_path = ckpt_dir / "best.pt"
    if best_path.is_file() and not cancelled:
        best_blob = torch.load(best_path, map_location=cfg.device, weights_only=True)
        model.load_state_dict(best_blob["model_state"], strict=True)
    if cfg.mode == "lora":
        merge_and_strip_lora(model)

    metrics_after = evaluate_stream(model, val_stream, cfg.seq_len, cfg.eval_batches, cfg.device)
    export_dir = output_dir / "export"
    model_id = (
        f"{model_family_id}-pilot-{int(time.time())}-{output_dir.name[:8]}"
        if model_family_id
        else f"xiona-{provenance.lower().removeprefix('xiona_')}-{int(time.time())}-{output_dir.name[:8]}"
    )
    provenance_manifest = {
        "model_id": model_id,
        "model_family_id": model_family_id,
        "product_version": product_version,
        "architecture": "XionaTransformer",
        "provenance": provenance,
        "base_model": base_model_id,
        "dataset_version": dataset_version,
        "dataset_sha256": dataset_sha256,
        "unique_parameters": model.parameter_count(),
        "format": "xiona_safetensors",
        "backend": "torch_xiona",
        "chat_template": "xiona_chatml",
        "license": (
            "UNDETERMINED_REQUIRES_REVIEW"
            if model_family_id
            else "XIONA-Project (derivative of dataset license)"
        ),
        "dataset_rights_summary": dataset_rights_summary,
        "created_at": time.time(),
        "disclaimer": (
            "Trained from random initialization by XIONA on the referenced dataset. "
            "Capability is bounded by dataset size and parameter count."
            if provenance == "XIONA_FROM_SCRATCH"
            else "Fine-tuned derivative; see base_model for original weight provenance."
        ),
    }
    model.save_checkpoint(export_dir, extra_metadata=provenance_manifest)
    tokenizer.save(export_dir)

    summary = {
        "model_id": model_id,
        "model_family_id": model_family_id,
        "product_version": product_version,
        "provenance": provenance,
        "base_model": base_model_id,
        "dataset_rights_summary": dataset_rights_summary,
        "parameters": model.parameter_count(),
        "trainable_params": model.parameter_count(trainable_only=True) if not lora_info else lora_info["trainable_params"],
        "lora": lora_info,
        "random_init_theoretical_loss": random_init_loss,
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "loss_reduction": round(metrics_before["val_loss"] - metrics_after["val_loss"], 5),
        "perplexity_improvement_pct": round(
            100.0 * (metrics_before["val_perplexity"] - metrics_after["val_perplexity"])
            / max(metrics_before["val_perplexity"], 1e-9),
            2,
        ),
        "steps_completed": len(history) and history[-1]["step"] or 0,
        "requested_seq_len": requested_seq_len,
        "effective_seq_len": eff_seq_len,
        "val_is_holdout": val_is_holdout,
        "cancelled": cancelled,
        "training_seconds": round(elapsed, 3),
        "avg_tokens_per_second": round(tokens_processed / max(elapsed, 1e-6), 1),
        "export_dir": str(export_dir),
        "history": history,
        "config": cfg.model_dump(mode="json"),
    }
    (output_dir / "training_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
