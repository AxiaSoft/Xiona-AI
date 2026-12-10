"""XIONA family checkpoint inventory, provenance enforcement, RAM gating, and loading."""
from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from xiona.contracts import (
    BaseLanguageBackend,
    CapabilityStatus,
    HealthReport,
    ModelProvenance,
    XionaComponent,
)
from xiona.core.config import XionaSettings
from xiona.hardware import HardwareOptimizationEngine
from xiona.memory.db import Database
from xiona.security import AuditLog, PathGuard
from .torch_backend import OnnxXionaBackend, TorchXionaBackend

MB = 1024 * 1024


class ModelDescriptor(BaseModel):
    id: str
    name: str
    path: str | None = None
    format: str  # xiona_safetensors | xiona_torch_int8 | onnx
    backend: str
    provenance: ModelProvenance
    publisher: str = "unknown"
    license: str = "unknown"
    base_model: str | None = None
    dataset_version: str | None = None
    params_b: float | None = None
    quantization: str | None = None
    chat_template: str = "chatml"
    size_bytes: int = 0
    estimated_ram_mb: float = 0.0
    min_profile: str = "low_end"
    languages: list[str] = []
    sha256: str | None = None
    installed: bool = False
    loaded: bool = False
    fits_current_budget: bool = True
    download_url: str | None = None
    disclaimer: str = ""
    eval_metrics: dict[str, Any] = Field(default_factory=dict)


class ModelManagementSystem(XionaComponent):
    name = "models"

    def __init__(
        self,
        settings: XionaSettings,
        hardware: HardwareOptimizationEngine,
        db: Database,
        path_guard: PathGuard,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.hardware = hardware
        self.db = db
        self.path_guard = path_guard
        self.audit = AuditLog(db.connect)
        self.backend: BaseLanguageBackend | None = None
        self.active_model_id: str | None = None
        self.load_info: dict[str, Any] = {}

    # ------------------------------------------------------------------ Discovery
    def list_models(self) -> list[ModelDescriptor]:
        # External catalogs, GGUF files, and arbitrary DB registrations are intentionally
        # not scanned: they are outside the product model allow-list.
        models: dict[str, ModelDescriptor] = {}
        # 3. XIONA-native checkpoints (models_dir + checkpoints_dir)
        roots = [self.settings.models_dir, self.settings.checkpoints_dir]
        seen_dirs: set[Path] = set()
        for root in roots:
            if not root.is_dir():
                continue
            for manifest_path in sorted(root.rglob("xiona_model.json")):
                directory = manifest_path.parent
                if directory in seen_dirs:
                    continue
                seen_dirs.add(directory)
                try:
                    manifest = json.loads(manifest_path.read_text("utf-8"))
                    params = int(manifest.get("unique_parameters", 0))
                    is_int8 = (directory / "model_int8.pt").is_file() and not (directory / "model.safetensors").is_file()
                    quant = manifest.get("quantization") or ("INT8_DYNAMIC" if is_int8 else "FP32")
                    weight_mb = params * (1.1 if is_int8 else 4.0) / MB
                    est = max(16.0, weight_mb * 1.25 + 16.0)
                    size = sum(f.stat().st_size for f in directory.iterdir() if f.is_file())
                    mid = manifest.get("model_id") or f"xiona:{directory.name}"
                    family_names = {"xio": "Xio", "xode": "Xode", "hoto": "Hoto", "dio": "Dio"}
                    family_name = family_names.get(manifest.get("model_family_id"), "XIONA")
                    product_version = manifest.get("product_version")
                    version_suffix = f" {product_version}" if isinstance(product_version, str) and re.fullmatch(r"v\d+\.\d+", product_version) else " · pilot (unreleased)"
                    models[mid] = ModelDescriptor(
                        id=mid,
                        name=f"{family_name}{version_suffix} ({params/1e6:.2f}M params, {quant})",
                        path=str(directory),
                        format="xiona_safetensors" if not is_int8 else "xiona_torch_int8",
                        backend="torch_xiona",
                        provenance=ModelProvenance(manifest.get("provenance", "XIONA_FROM_SCRATCH")),
                        publisher="XIONA Project",
                        license=manifest.get("license", "XIONA-Project"),
                        base_model=manifest.get("base_model"),
                        dataset_version=manifest.get("dataset_version"),
                        params_b=round(params / 1e9, 6),
                        quantization=quant,
                        chat_template=manifest.get("chat_template", "xiona_chatml"),
                        size_bytes=size,
                        estimated_ram_mb=round(est, 1),
                        installed=True,
                        sha256=manifest.get("dataset_sha256"),
                        disclaimer=manifest.get("disclaimer", ""),
                    )
                    if (directory / "model.onnx").is_file() or (directory / "model.int8.onnx").is_file():
                        int8_onnx = (directory / "model.int8.onnx").is_file()
                        graph = directory / ("model.int8.onnx" if int8_onnx else "model.onnx")
                        models[mid + ":onnx"] = models[mid].model_copy(
                            update={
                                "id": mid + ":onnx",
                                "name": models[mid].name + " [ONNX Runtime]",
                                "format": "onnx",
                                "backend": "onnxruntime_xiona",
                                "quantization": "INT8_DYNAMIC" if int8_onnx else "FP32_ONNX",
                                "estimated_ram_mb": round(graph.stat().st_size / MB * 1.4 + 24.0, 1),
                            }
                        )
                except Exception as exc:
                    logger.warning("Skipping unreadable XIONA checkpoint %s: %s", directory, exc)
                    continue

        # Product inference is deliberately restricted to independently trained family
        # checkpoints. UI filtering is not a security boundary: every backend caller,
        # auto-loader, and API route consumes this same allow-listed inventory.
        models = {mid: m for mid, m in models.items() if self._is_xiona_family_checkpoint(m)}
        for mid, m in list(models.items()):
            if mid == self.active_model_id:
                m.loaded = True
            if m.installed:
                ok, _ = self.hardware.can_allocate(m.estimated_ram_mb)
                m.fits_current_budget = ok
        return sorted(models.values(), key=lambda m: (not m.loaded, not m.installed, m.estimated_ram_mb))

    @staticmethod
    def _is_xiona_family_checkpoint(desc: ModelDescriptor) -> bool:
        if desc.provenance != ModelProvenance.XIONA_FROM_SCRATCH or not desc.path:
            return False
        if desc.backend not in {"torch_xiona", "onnxruntime_xiona"}:
            return False
        try:
            directory = Path(desc.path)
            manifest_path = directory / "xiona_model.json"
            if not manifest_path.is_file() or not (directory / "tokenizer.json").is_file():
                return False
            if not any((directory / name).is_file() for name in ("model.safetensors", "model.pt", "model_int8.pt", "model.onnx", "model.int8.onnx")):
                return False
            manifest = json.loads(manifest_path.read_text("utf-8"))
            return (
                manifest.get("provenance") == "XIONA_FROM_SCRATCH"
                and manifest.get("model_family_id") in {"xio", "xode"}
                and manifest.get("architecture") == "XionaTransformer"
                and manifest.get("base_model") is None
            )
        except (OSError, ValueError, TypeError):
            return False

    def get_descriptor(self, model_id: str) -> ModelDescriptor:
        for m in self.list_models():
            if m.id == model_id:
                return m
        raise KeyError(f"Unknown model '{model_id}'")

    # ------------------------------------------------------------------ Load / Unload
    def load_model(self, model_id: str, n_ctx: int | None = None) -> dict[str, Any]:
        desc = self.get_descriptor(model_id)
        if not self._is_xiona_family_checkpoint(desc):
            raise PermissionError("Only verified XIONA family checkpoints trained from random initialization can be loaded.")
        if not desc.installed or not desc.path:
            raise FileNotFoundError(
                f"Model '{model_id}' is not installed locally. Train a permitted XIONA family checkpoint first."
            )
        resolved = self.path_guard.resolve(desc.path, must_exist=True)
        if self.active_model_id and self.active_model_id != model_id:
            self.unload_model()
        if self.active_model_id == model_id and self.backend is not None and self.backend.is_loaded:
            if n_ctx is None or n_ctx == self.load_info.get("n_ctx"):
                return {"model_id": model_id, "already_loaded": True, **self.load_info}

        # Re-probe hardware immediately before allocating weights.
        ok, reason = self.hardware.can_allocate(desc.estimated_ram_mb)
        if not ok:
            raise MemoryError(reason)

        opts = self.hardware.runtime_options()
        if n_ctx is not None:
            opts["n_ctx"] = max(128, min(int(n_ctx), opts["n_ctx"]))
        if desc.backend == "torch_xiona":
            backend: BaseLanguageBackend = TorchXionaBackend()
        elif desc.backend == "onnxruntime_xiona":
            backend = OnnxXionaBackend()
        else:
            raise ValueError(f"Unsupported XIONA family backend '{desc.backend}'")
        opts["model_id"] = model_id
        info = backend.load(str(resolved), **opts)
        self.backend = backend
        self.active_model_id = model_id
        self.load_info = info
        self.hardware.refresh()
        self.audit.record(
            "model.loaded",
            details={"model_id": model_id, "provenance": desc.provenance.value, "n_ctx": info.get("n_ctx")},
        )
        self._sync_registry(desc)
        return {"model_id": model_id, "provenance": desc.provenance.value, **info}

    def unload_model(self) -> bool:
        was_loaded = self.backend is not None
        if self.backend is not None:
            self.backend.unload()
        old = self.active_model_id
        self.backend = None
        self.active_model_id = None
        self.load_info = {}
        self.hardware.refresh()
        if old:
            self.audit.record("model.unloaded", details={"model_id": old})
        return was_loaded

    def auto_load_best(self) -> dict[str, Any] | None:
        """Select the best installed XIONA family model that fits the safe RAM budget."""
        if self.active_model_id:
            return {"model_id": self.active_model_id, **self.load_info}
        profile_rank = {"low_end": 0, "standard": 1, "high_performance": 2}
        current_rank = profile_rank[self.hardware.active_profile.spec.name.value]
        candidates = [
            m for m in self.list_models()
            if m.installed
            and m.backend in {"torch_xiona", "onnxruntime_xiona"}
            and m.fits_current_budget
            and profile_rank.get(m.min_profile, 0) <= current_rank
        ]
        if not candidates:
            return None
        best = max(candidates, key=lambda m: (m.params_b or 0.0, -m.estimated_ram_mb))
        return self.load_model(best.id)

    def _sync_registry(self, desc: ModelDescriptor) -> None:
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO model_registry (id, path, format, backend, provenance, base_model, "
                "dataset_version, params_b, quantization, chat_template, sha256, license, created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(id) DO UPDATE SET path=excluded.path, quantization=excluded.quantization",
                (
                    desc.id, desc.path or "", desc.format, desc.backend, desc.provenance.value,
                    desc.base_model, desc.dataset_version, desc.params_b, desc.quantization,
                    desc.chat_template, desc.sha256, desc.license, time.time(),
                ),
            )

    def status(self) -> dict[str, Any]:
        models = self.list_models()
        active = next((m for m in models if m.id == self.active_model_id), None)
        return {
            "active_model_id": active.id if active else None,
            "active_provenance": active.provenance.value if active else None,
            "load_info": self.load_info if active else {},
            "installed_count": sum(1 for model in models if model.installed),
        }

    def capabilities(self) -> list[CapabilityStatus]:
        installed = [model for model in self.list_models() if model.installed]
        return [CapabilityStatus(
            name="language.generation",
            available=bool(installed),
            backend="xiona_transformer" if installed else None,
            detail=(
                "Verified Xio/Xode from-scratch family checkpoints are available."
                if installed else
                "No trained XIONA family checkpoint is installed; third-party model weights are disabled."
            ),
        )]

    def health(self) -> HealthReport:
        if not self._started:
            state = "stopped"
        elif self.list_models():
            state = "ok"
        else:
            state = "unavailable"
        return HealthReport(
            component=self.name,
            status=state,
            details={"active_model_id": self.status()["active_model_id"], "installed_count": self.status()["installed_count"]},
        )

    def register_external_path(self, path: str, model_id: str | None = None) -> ModelDescriptor:
        """External model imports are disabled by the product provenance policy."""
        raise PermissionError("External model registration is disabled; only XIONA family checkpoints are permitted.")

    def register_xiona_export(self, export_dir: Path) -> str:
        """Register a verified from-scratch XIONA family checkpoint into the model store."""
        manifest_path = export_dir / "xiona_model.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing xiona_model.json in {export_dir}")
        manifest = json.loads(manifest_path.read_text("utf-8"))
        prov = manifest.get("provenance")
        has_weights = any((export_dir / name).is_file() for name in ("model.safetensors", "model.pt", "model_int8.pt", "model.onnx", "model.int8.onnx"))
        if (
            not has_weights
            or not (export_dir / "tokenizer.json").is_file()
            or prov != "XIONA_FROM_SCRATCH"
            or manifest.get("model_family_id") not in {"xio", "xode"}
            or manifest.get("architecture") != "XionaTransformer"
            or manifest.get("base_model") is not None
        ):
            raise ValueError("Only verified from-scratch XIONA family exports can be registered for product inference.")
        mid = manifest["model_id"]
        target = self.settings.models_dir / "xiona_native" / mid
        if target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(export_dir, target)
        self.audit.record(
            "model.registered_xiona_native",
            details={"model_id": mid, "provenance": prov, "dataset_version": manifest.get("dataset_version")},
        )
        return mid

    def download_catalog_model(
        self, catalog_id: str, confirm_online: bool = False
    ) -> dict[str, Any]:
        """Third-party model downloads are disabled by the product provenance policy."""
        raise PermissionError("Third-party model downloads are disabled; only XIONA family checkpoints are permitted.")
