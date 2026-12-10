"""Small, from-scratch Xio pilot trainer; not a large-scale pretraining system."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from xiona.corpus_manifest import load_text_splits
from xiona.model_families import get_model_family


def train_text_family_pilot(
    family_id: str,
    manifest_path: Path,
    output_dir: Path,
    *,
    steps: int = 200,
    vocab_size: int = 8000,
    device: str = "auto",
    max_corpus_bytes: int = 4 * 1024 * 1024,
) -> dict[str, Any]:
    """Train a bounded text-family pilot from random initialization on reviewed local text.

    This deliberately caps the corpus at 4 MiB and loads it in memory. The pilot validates
    the end-to-end path only; it is not a production-scale pretraining system.
    """
    if family_id not in {"xio", "xode"}:
        raise ValueError(f"No text-family pilot trainer is available for {family_id!r}")
    family = get_model_family(family_id)
    if family.get("from_scratch_training_supported") is not True:
        raise ValueError(f"{family_id} from-scratch pilot is not enabled in the family registry")

    if not 1 <= int(steps) <= 1_000_000:
        raise ValueError("steps must be between 1 and 1,000,000")
    if not 266 <= int(vocab_size) <= 1_000_000:
        raise ValueError(
            "vocab_size must be between 266 and 1,000,000 for the byte-level tokenizer"
        )
    manifest_path = Path(manifest_path).expanduser()
    train_texts, validation_texts, corpus = load_text_splits(
        manifest_path, max_total_bytes=max_corpus_bytes
    )
    if corpus["family_id"] != family_id:
        raise ValueError(
            f"{family_id} pilot requires family_id={family_id!r}, got {corpus['family_id']!r}"
        )

    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty pilot output directory: {output_dir}"
        )

    try:
        import torch
        from xiona.nn.tokenizer import XionaTokenizer
        from xiona.nn.trainer import TrainingConfig, train_xiona_model
    except ImportError as exc:
        raise RuntimeError(
            f"{family_id} pilot training requires the project's [nn] dependencies "
            "(PyTorch and tokenizers). "
            "No model weights are downloaded or loaded."
        ) from exc

    if device == "auto":
        chosen_device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA-capable PyTorch device is available")
        chosen_device = "cuda"
    elif device == "cpu":
        chosen_device = "cpu"
    else:
        raise ValueError("device must be one of: auto, cpu, cuda")

    tokenizer, tokenizer_stats = XionaTokenizer.train(
        train_texts,
        vocab_size=vocab_size,
        min_frequency=1,
        output_dir=output_dir / "tokenizer",
    )
    architecture = dict(family["pilot_architecture"])
    step_count = max(1, int(steps))
    cfg = TrainingConfig(
        mode="from_scratch",
        model_arch=architecture,
        base_checkpoint=None,
        steps=step_count,
        batch_size=4,
        seq_len=min(128, int(architecture["max_seq_len"])),
        learning_rate=3e-4,
        warmup_steps=max(2, min(20, step_count // 10)),
        eval_interval=max(10, min(50, step_count // 4)),
        eval_batches=4,
        seed=42,
        device=chosen_device,
        threads=max(1, min(8, torch.get_num_threads())) if chosen_device == "cpu" else 1,
    )
    rights_summary = {
        "rights_legality_verified": False,
        "entries": [
            {
                key: entry[key]
                for key in (
                    "id",
                    "path",
                    "sha256",
                    "language",
                    "split",
                    "license_id",
                    "rights_evidence",
                    "rights_review_status",
                    "source",
                )
            }
            for entry in corpus["entries"]
        ],
    }
    summary = train_xiona_model(
        train_texts=train_texts,
        val_texts=validation_texts,
        tokenizer=tokenizer,
        cfg=cfg,
        output_dir=output_dir,
        dataset_version=corpus["dataset_id"],
        dataset_sha256=corpus["manifest_sha256"],
        model_family_id=family_id,
        product_version="pilot-unreleased",
        dataset_rights_summary=rights_summary,
    )
    summary["pilot_only"] = True
    summary["quality_claim"] = "No claim of production quality or 100-language coverage."
    summary["corpus_validation"] = {
        "manifest_sha256": corpus["manifest_sha256"],
        "entry_count": corpus["entry_count"],
        "language_entry_counts": corpus["language_entry_counts"],
        "rights_declarations_checked": corpus["rights_declarations_checked"],
        "rights_legality_verified": False,
    }
    summary["tokenizer_stats"] = tokenizer_stats.model_dump()
    return summary


def train_xio_pilot(
    manifest_path: Path,
    output_dir: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Backward-compatible entry point for the initial Xio-only CLI/API."""
    return train_text_family_pilot("xio", manifest_path, output_dir, **kwargs)
