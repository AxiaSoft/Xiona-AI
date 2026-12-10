"""Continuous Learning Engine: coordinates approval -> dataset -> train -> eval -> gated promotion.

Also supports immediate knowledge updates *without* weight retraining via verified semantic memory,
with before/after retrieval metrics so knowledge updates are measurable too.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from xiona.contracts import CapabilityStatus, HealthReport, XionaComponent
from xiona.core.config import XionaSettings
from xiona.hardware import HardwareOptimizationEngine
from xiona.inference import ModelManagementSystem
from xiona.memory import LongTermMemoryEngine
from xiona.memory.db import new_id
from xiona.multilingual import MultilingualProcessingEngine
from xiona.security import PathGuard
from .datasets import DatasetBuilder
from .evals import (
    evaluate_generation,
    evaluate_language_detection,
    evaluate_memory_retrieval,
)
from .feedback import FeedbackCollector
from .knowledge import DocumentIngestor


class ContinuousLearningEngine(XionaComponent):
    name = "learning"

    def __init__(
        self,
        settings: XionaSettings,
        memory: LongTermMemoryEngine,
        multilingual: MultilingualProcessingEngine,
        models: ModelManagementSystem,
        hardware: HardwareOptimizationEngine,
        path_guard: PathGuard,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.memory = memory
        self.ml = multilingual
        self.models = models
        self.hardware = hardware
        self.feedback = FeedbackCollector(memory.db, memory.audit)
        self.documents = DocumentIngestor(memory, multilingual, path_guard)
        self.datasets = DatasetBuilder(
            memory.db, settings.datasets_dir, multilingual, memory.audit,
            redact_pii=settings.redact_pii_in_datasets,
        )
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ Evaluations
    def run_evaluations(self, include_generation: bool = False) -> dict[str, Any]:
        report: dict[str, Any] = {
            "timestamp": time.time(),
            "language_detection": evaluate_language_detection(self.ml),
            "memory_retrieval": evaluate_memory_retrieval(self.settings),
        }
        if include_generation:
            if self.models.backend is not None and self.models.backend.is_loaded:
                report["generation_qa"] = evaluate_generation(self.models)
            else:
                report["generation_qa"] = {
                    "skipped": True, "reason": "No language model currently loaded."
                }
        self.memory.audit.record("learning.evaluation_run", details={
            "detection_acc": report["language_detection"]["accuracy"],
            "retrieval_r_at_3": report["memory_retrieval"].get("recall_at_3"),
            "generation_acc": report.get("generation_qa", {}).get("accuracy"),
        })
        return report

    # ------------------------------------------------------------------ Background jobs
    def start_training_job(
        self,
        dataset_version: str | None = None,
        mode: str = "from_scratch",
        steps: int = 200,
        vocab_size: int = 4000,
        base_model_id: str | None = None,
        learning_rate: float = 1e-3,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        auto_promote: bool = True,
        arch_overrides: dict[str, Any] | None = None,
    ) -> str:
        from xiona.nn import TrainingConfig

        if mode in ("full_finetune", "lora"):
            if not base_model_id:
                raise ValueError(f"mode='{mode}' requires base_model_id (a XIONA-native checkpoint).")
            desc = self.models.get_descriptor(base_model_id)
            if not desc.path or desc.backend != "torch_xiona":
                raise ValueError("Fine-tuning currently targets XIONA-native PyTorch checkpoints.")
            base_ckpt = Path(desc.path)
        else:
            base_ckpt = None

        # Size architecture conservatively to hardware profile.
        if self.hardware.active_profile.spec.name.value == "low_end":
            default_arch = {
                "d_model": 128, "n_layers": 4, "n_heads": 4, "n_kv_heads": 2,
                "d_ff": 352, "max_seq_len": 256, "dropout": 0.0, "tie_embeddings": True,
            }
            default_seq = 128
            default_batch = 4
        else:
            default_arch = {
                "d_model": 256, "n_layers": 6, "n_heads": 8, "n_kv_heads": 4,
                "d_ff": 704, "max_seq_len": 512, "dropout": 0.05, "tie_embeddings": True,
            }
            default_seq = 256
            default_batch = 8
        if base_ckpt is not None and (base_ckpt / "config.json").is_file():
            # Fine-tuning must preserve the parent checkpoint's architecture & RoPE context limit.
            parent_cfg = json.loads((base_ckpt / "config.json").read_text("utf-8"))
            for k in ("d_model", "n_layers", "n_heads", "n_kv_heads", "d_ff", "max_seq_len", "tie_embeddings"):
                if k in parent_cfg:
                    default_arch[k] = parent_cfg[k]
            default_arch["dropout"] = 0.0
        if arch_overrides:
            default_arch.update(arch_overrides)

        cfg = TrainingConfig(
            mode=mode,
            model_arch=default_arch,
            base_checkpoint=base_ckpt,
            steps=steps,
            batch_size=default_batch,
            seq_len=min(default_seq, int(default_arch["max_seq_len"])),
            learning_rate=learning_rate,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            warmup_steps=max(2, min(20, steps // 10)),
            eval_interval=max(10, min(50, steps // 4)),
            threads=self.hardware.active_profile.effective_threads,
        )
        job_id = new_id()[:12]
        cancel = threading.Event()
        with self._lock:
            self._cancel_events[job_id] = cancel
            self._jobs[job_id] = {
                "job_id": job_id, "type": "training", "status": "queued",
                "mode": mode, "dataset_version": dataset_version or "auto",
                "created_at": time.time(), "progress": [], "result": None, "error": None,
            }
            with self.memory.db.connect() as conn:
                conn.execute(
                    "INSERT INTO training_runs (id, dataset_version, mode, status, started_at, config_json) "
                    "VALUES (?,?,?,?,?,?)",
                    (job_id, dataset_version or "auto", mode, "queued", time.time(), cfg.model_dump_json()),
                )
        thread = threading.Thread(
            target=self._run_training_worker,
            args=(job_id, dataset_version, cfg, vocab_size, auto_promote, cancel),
            name=f"xiona-train-{job_id}",
            daemon=True,
        )
        thread.start()
        return job_id

    def _set_job(self, job_id: str, **updates: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(updates)

    def _run_training_worker(
        self,
        job_id: str,
        dataset_version: str | None,
        cfg: Any,
        vocab_size: int,
        auto_promote: bool,
        cancel: threading.Event,
    ) -> None:
        run_dir = self.settings.checkpoints_dir / f"run-{job_id}"
        promoted = False
        try:
            self._set_job(job_id, status="building_dataset", started_at=time.time())
            if dataset_version is None:
                ds = self.datasets.build()
                dataset_version = ds["version"]
                ds_sha = ds["sha256"]
            else:
                with self.memory.db.read() as conn:
                    row = conn.execute("SELECT sha256 FROM datasets WHERE version = ?", (dataset_version,)).fetchone()
                if row is None:
                    raise KeyError(f"Dataset '{dataset_version}' not found")
                ds_sha = row["sha256"]
            self._set_job(job_id, dataset_version=dataset_version, status="training")
            train_texts, val_texts = self.datasets.load_split(dataset_version)
            if not train_texts:
                raise ValueError("Training split is empty; add more approved samples.")

            from xiona.nn import XionaTokenizer, train_xiona_model

            if cfg.base_checkpoint is not None and (cfg.base_checkpoint / "tokenizer.json").is_file():
                tokenizer = XionaTokenizer.load(cfg.base_checkpoint)
            else:
                tokenizer, tok_stats = XionaTokenizer.train(
                    [*train_texts, *val_texts],
                    vocab_size=vocab_size,
                    min_frequency=1,
                    output_dir=run_dir / "tokenizer",
                )

            def on_progress(point: dict[str, Any]) -> None:
                with self._lock:
                    hist = self._jobs[job_id]["progress"]
                    hist.append(point)
                    self._jobs[job_id]["progress"] = hist[-200:]

            summary = train_xiona_model(
                train_texts=train_texts,
                val_texts=val_texts,
                tokenizer=tokenizer,
                cfg=cfg,
                output_dir=run_dir,
                dataset_version=dataset_version,
                dataset_sha256=ds_sha,
                progress_callback=on_progress,
                stop_event=cancel,
            )
            before_loss = summary["metrics_before"]["val_loss"]
            after_loss = summary["metrics_after"]["val_loss"]
            min_improvement = 1e-4
            val_is_holdout = bool(summary.get("val_is_holdout", bool(val_texts)))
            improved = val_is_holdout and (after_loss < before_loss - min_improvement)
            gate_passed = improved and not summary["cancelled"]
            registered_id: str | None = None
            if gate_passed and auto_promote:
                registered_id = self.models.register_xiona_export(Path(summary["export_dir"]))
                promoted = True
            summary["registered_model_id"] = registered_id
            summary["promotion_gate"] = {
                "passed": gate_passed,
                "criterion": (
                    f"val_is_holdout and val_loss_after < val_loss_before - {min_improvement} "
                    "and not cancelled"
                ),
                "val_is_holdout": val_is_holdout,
                "val_loss_before": before_loss,
                "val_loss_after": after_loss,
                "min_improvement": min_improvement,
                "auto_promote_requested": auto_promote,
                "auto_promoted": promoted,
                "reason": (
                    "promoted"
                    if promoted
                    else (
                        "gate passed; auto_promote=False (checkpoint saved without catalog registration)"
                        if gate_passed
                        else "no held-out validation split (single-sample/train-only diagnostic)"
                        if not val_is_holdout
                        else "cancelled before completion"
                        if summary["cancelled"]
                        else "held-out validation loss did not measurably improve"
                    )
                ),
            }
            final_status = "cancelled" if summary["cancelled"] else "completed"
            self._set_job(job_id, status=final_status, result=summary, finished_at=time.time())
            self.memory.audit.record(
                "learning.training_finished",
                details={
                    "job_id": job_id, "status": final_status, "improved": improved,
                    "before_loss": before_loss, "after_loss": after_loss, "model_id": registered_id,
                },
            )
        except Exception as exc:
            tb = traceback.format_exc()
            self._set_job(job_id, status="failed", error=str(exc), traceback=tb, finished_at=time.time())
        finally:
            job = self._jobs.get(job_id, {})
            res = job.get("result") or {}
            with self.memory.db.connect() as conn:
                conn.execute(
                    "UPDATE training_runs SET status=?, metrics_before_json=?, metrics_after_json=?, "
                    "finished_at=?, artifact_path=?, promoted=? WHERE id=?",
                    (
                        job.get("status", "failed"),
                        json.dumps(res.get("metrics_before", {})),
                        json.dumps(res.get("metrics_after", {})),
                        time.time(),
                        res.get("export_dir"),
                        1 if promoted else 0,
                        job_id,
                    ),
                )
            self._cancel_events.pop(job_id, None)

    def cancel_job(self, job_id: str) -> bool:
        ev = self._cancel_events.get(job_id)
        if ev is None:
            return False
        ev.set()
        self._set_job(job_id, status="cancelling")
        return True

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return json.loads(json.dumps(job, default=str))
        with self.memory.db.read() as conn:
            r = conn.execute("SELECT * FROM training_runs WHERE id = ?", (job_id,)).fetchone()
        if r is None:
            return None
        return {
            "job_id": r["id"], "type": "training", "status": r["status"], "mode": r["mode"],
            "dataset_version": r["dataset_version"],
            "result": {
                "metrics_before": json.loads(r["metrics_before_json"] or "{}"),
                "metrics_after": json.loads(r["metrics_after_json"] or "{}"),
                "export_dir": r["artifact_path"],
            },
            "promoted": bool(r["promoted"]), "started_at": r["started_at"], "finished_at": r["finished_at"],
        }

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            mem_jobs = sorted(
                (json.loads(json.dumps({k: v for k, v in j.items() if k not in ("progress", "traceback")}, default=str))
                 for j in self._jobs.values()),
                key=lambda j: j.get("created_at", 0), reverse=True,
            )
        with self.memory.db.read() as conn:
            rows = conn.execute(
                "SELECT id, mode, status, dataset_version, started_at, finished_at, promoted FROM training_runs "
                "ORDER BY started_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        known = {j["job_id"] for j in mem_jobs}
        for r in rows:
            if r["id"] not in known:
                mem_jobs.append({
                    "job_id": r["id"], "mode": r["mode"], "status": r["status"],
                    "dataset_version": r["dataset_version"], "started_at": r["started_at"],
                    "finished_at": r["finished_at"], "promoted": bool(r["promoted"]),
                })
        return mem_jobs[:limit]

    def knowledge_update_without_retraining(
        self, text: str, title: str, verified: bool = True, test_query: str | None = None
    ) -> dict[str, Any]:
        """Immediate RAG knowledge update: measure retrieval before/after ingesting a verified fact."""
        before_hits = (
            [h.id for h in self.memory.retrieve(test_query, k=3)] if test_query else []
        )
        ing = self.documents.ingest(
            source_path="", text_override=text, title=title, verified=verified
        )
        after = self.memory.retrieve(test_query, k=3) if test_query else []
        after_top = bool(after and after[0].metadata.get("document_id") == ing["document_id"]) if test_query and verified else None
        self.memory.audit.record(
            "learning.knowledge_update_no_retrain",
            details={"document_id": ing["document_id"], "verified": verified, "retrieved_top1_after": after_top},
        )
        return {
            "method": "verified_semantic_memory_update (no weight retraining)",
            "ingestion": ing,
            "verification_query": test_query,
            "top1_hit_before": len(before_hits) > 0 and before_hits[0] in (after[0].id if after else ""),
            "new_knowledge_retrieved_at_rank1": after_top,
            "top_results_after": [{"content": h.content[:160], "score": h.score} for h in after],
        }

    def capabilities(self) -> list[CapabilityStatus]:
        try:
            import torch  # noqa: F401

            nn_ok = True
        except ImportError:
            nn_ok = False
        try:
            import pypdf  # noqa: F401

            pdf_ok = True
        except ImportError:
            pdf_ok = False
        return [
            CapabilityStatus(
                name="learning.approved_dataset_versioning",
                available=True,
                backend="sqlite+sha256_jsonl",
                detail="Approved-only turns, corrections (SFT/DPO), verified docs; PII redaction.",
            ),
            CapabilityStatus(
                name="learning.from_scratch_and_lora_training",
                available=nn_ok,
                backend="pytorch_adamw_cosine" if nn_ok else None,
                detail="Real gradient updates, held-out val perplexity, improvement-gated promotion.",
            ),
            CapabilityStatus(
                name="learning.knowledge_update_no_retrain",
                available=True,
                backend="verified_semantic_memory",
                detail="Immediate RAG knowledge updates verified by before/after retrieval checks.",
            ),
            CapabilityStatus(
                name="learning.pdf_ingestion",
                available=pdf_ok,
                backend="pypdf" if pdf_ok else None,
                detail="Text-layer PDF extraction (scanned PDFs require optional OCR in Phase 2).",
            ),
            CapabilityStatus(
                name="learning.gguf_weight_finetuning",
                available=False,
                backend=None,
                detail="GGUF is an inference-only quantized format. To adapt external pretrained weights "
                "by fine-tuning, load HF-format weights with PEFT/Transformers (Phase 2) then convert "
                "to GGUF. External GGUFs currently adapt via RAG memory + prompt grounding.",
                install_hint="pip install transformers peft datasets (Phase 2 adapter)",
            ),
        ]

    def health(self) -> HealthReport:
        active = [j for j in self._jobs.values() if j["status"] in ("queued", "building_dataset", "training")]
        return HealthReport(
            component=self.name,
            status="ok",
            details={
                "active_jobs": len(active),
                "datasets_built": len(self.datasets.list_datasets()),
                "feedback_entries": len(self.feedback.list_feedback(limit=1000)),
                "documents": len(self.documents.list_documents()),
            },
        )
