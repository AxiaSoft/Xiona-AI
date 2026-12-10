"""Independent Image Generation Engine (Diffusers: text2img, img2img, inpainting).

Runs fully locally once weights are installed. Enforces profile-based resolution limits and
memory-saving attention/VAE slicing on CPU. Never returns placeholder images.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from xiona.contracts import BaseImageEngine, CapabilityStatus, HealthReport, XionaComponent
from xiona.core.config import XionaSettings
from xiona.hardware import HardwareOptimizationEngine
from xiona.security import AuditLog, PathGuard

STYLE_PRESETS: dict[str, dict[str, str]] = {
    "none": {"suffix": "", "negative": "low quality, blurry, deformed, watermark, text"},
    "photorealistic": {
        "suffix": ", photorealistic, natural lighting, sharp focus, 35mm photography, high detail",
        "negative": "cartoon, painting, illustration, cgi, 3d render, plastic skin, blurry, watermark",
    },
    "watercolor": {
        "suffix": ", delicate watercolor painting, soft washes, textured cold-press paper, artistic",
        "negative": "photorealistic, harsh edges, digital noise, watermark",
    },
    "oil_painting": {
        "suffix": ", classical oil painting on canvas, visible brushstrokes, rich chiaroscuro lighting",
        "negative": "photo, digital art, flat colors, watermark",
    },
    "anime": {
        "suffix": ", anime illustration, clean lineart, cel shading, vibrant studio background",
        "negative": "photorealistic, 3d, extra limbs, bad hands, watermark",
    },
    "cyberpunk": {
        "suffix": ", cyberpunk concept art, neon rim lighting, rain reflections, cinematic wide shot",
        "negative": "blurry, low contrast, daylight flat lighting, watermark",
    },
    "pencil_sketch": {
        "suffix": ", detailed graphite pencil sketch on paper, cross-hatching, monochrome",
        "negative": "color, painting, photo, watermark",
    },
    "isometric_3d": {
        "suffix": ", isometric 3d diorama, soft global illumination, octane render, pastel palette",
        "negative": "flat 2d, sketch, cluttered, watermark",
    },
}


class ImageGenerationEngine(XionaComponent, BaseImageEngine):
    name = "image"

    def __init__(
        self,
        settings: XionaSettings,
        hardware: HardwareOptimizationEngine,
        audit: AuditLog,
        path_guard: PathGuard,
    ) -> None:
        super().__init__()
        self.settings = settings
        self.hardware = hardware
        self.audit = audit
        self.guard = path_guard
        self._pipes: dict[str, Any] = {}
        self._active_model_dir: Path | None = None
        self._mode_override: str | None = None

    def list_local_checkpoints(self) -> list[Path]:
        # External Diffusers checkpoints are intentionally not discovered or loaded.
        return []

    def availability(self) -> tuple[bool, str]:
        return False, (
            "Hoto is not released. Third-party diffusion checkpoints are disabled; "
            "image generation will become available only with a verified XIONA-owned Hoto model."
        )

    def _align(self, value: int, cap: int) -> int:
        v = max(64, min(int(value), cap))
        return (v // 8) * 8

    def _load_pipeline(self, mode: str, model_dir: Path) -> Any:
        import torch
        from diffusers import (
            AutoPipelineForImage2Image,
            AutoPipelineForInpainting,
            AutoPipelineForText2Image,
        )

        if self._active_model_dir != model_dir:
            self.unload()
        key = f"{model_dir}:{mode}"
        if key in self._pipes:
            return self._pipes[key]
        cls = {
            "text2img": AutoPipelineForText2Image,
            "img2img": AutoPipelineForImage2Image,
            "inpaint": AutoPipelineForInpainting,
        }[mode]
        pipe = cls.from_pretrained(
            str(model_dir), local_files_only=True, torch_dtype=torch.float32, safety_checker=None
        )
        pipe.enable_attention_slicing("max")
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        pipe.set_progress_bar_config(disable=True)
        pipe.to("cpu")
        self._pipes = {key: pipe}
        self._active_model_dir = model_dir
        return pipe

    def generate(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 4,
        guidance_scale: float = 0.0,
        seed: int | None = None,
        style: str = "none",
        model_dir: str | None = None,
        init_image: Path | None = None,
        strength: float = 0.75,
        mask_image: Path | None = None,
        output_path: Path | None = None,
        allow_low_end_override: bool = False,
    ) -> dict[str, Any]:
        ok, reason = self.availability()
        if not ok:
            raise RuntimeError(f"Image generation unavailable: {reason}")
        ap = self.hardware.active_profile
        cap = ap.spec.image_max_side
        if not ap.spec.allow_local_image_gen and not allow_low_end_override:
            raise MemoryError(
                f"Active profile '{ap.spec.name.value}' disables local image generation by default "
                f"(RAM={self.hardware.snapshot.memory.available_mb:.0f} MB). "
                "Pass allow_low_end_override=True for <=256px CPU generation."
            )
        ckpts = self.list_local_checkpoints()
        if model_dir:
            chosen = self.guard.resolve(model_dir, must_exist=True)
        else:
            chosen = ckpts[0]
        if style not in STYLE_PRESETS:
            raise ValueError(f"Unknown style '{style}'. Choices: {sorted(STYLE_PRESETS)}")
        preset = STYLE_PRESETS[style]
        full_prompt = prompt.strip() + preset["suffix"]
        neg = ", ".join(x for x in [negative_prompt.strip(), preset["negative"]] if x)

        w, h = self._align(width, cap), self._align(height, cap)
        clamped = (w != width or h != height)
        mode = "text2img"
        kwargs: dict[str, Any] = {
            "prompt": full_prompt,
            "negative_prompt": neg or None,
            "num_inference_steps": max(1, min(int(steps), 50)),
            "guidance_scale": float(guidance_scale),
        }
        if mask_image is not None and init_image is None:
            raise ValueError("Inpainting requires both init_image (base image) and mask_image (white=repaint).")
        if mask_image is not None:
            from PIL import Image

            mode = "inpaint"
            init_p = self.guard.resolve(init_image)
            mask_p = self.guard.resolve(mask_image)
            kwargs["image"] = Image.open(init_p).convert("RGB").resize((w, h))
            kwargs["mask_image"] = Image.open(mask_p).convert("L").resize((w, h))
            kwargs["strength"] = max(0.05, min(1.0, strength))
        elif init_image is not None:
            from PIL import Image

            mode = "img2img"
            init_p = self.guard.resolve(init_image)
            kwargs["image"] = Image.open(init_p).convert("RGB").resize((w, h))
            kwargs["strength"] = max(0.05, min(1.0, strength))
        else:
            kwargs["width"] = w
            kwargs["height"] = h

        import torch

        actual_seed = seed if seed is not None else int(torch.seed() % (2**31 - 1))
        kwargs["generator"] = torch.Generator(device="cpu").manual_seed(actual_seed)
        pipe = self._load_pipeline(mode, chosen)
        t0 = time.perf_counter()
        result = pipe(**kwargs)
        elapsed = time.perf_counter() - t0
        image = result.images[0]

        out_dir = self.settings.artifacts_dir / "images"
        out_dir.mkdir(parents=True, exist_ok=True)
        if output_path is None:
            output_path = out_dir / f"img-{int(time.time() * 1000)}-{actual_seed}.png"
        image.save(output_path, format="PNG")
        meta = {
            "output_path": str(output_path),
            "mode": mode,
            "style": style,
            "width": w,
            "height": h,
            "resolution_clamped_to_profile": clamped,
            "steps": kwargs["num_inference_steps"],
            "guidance_scale": guidance_scale,
            "seed": actual_seed,
            "seconds": round(elapsed, 3),
            "checkpoint": str(chosen),
            "provenance": "EXTERNAL_PRETRAINED_DIFFUSION",
            "prompt_interpreted": full_prompt,
        }
        output_path.with_suffix(".json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.audit.record("multimodal.image_generated", details={
            "mode": mode, "width": w, "height": h, "seconds": meta["seconds"],
        })
        return meta

    def unload(self) -> None:
        self._pipes.clear()
        self._active_model_dir = None
        try:
            import gc
            from xiona.inference.llama_cpp_backend import _release_heap_to_os

            gc.collect()
            _release_heap_to_os()
        except Exception:
            pass

    async def stop(self) -> None:
        self.unload()
        await super().stop()

    def capabilities(self) -> list[CapabilityStatus]:
        ok, reason = self.availability()
        return [
            CapabilityStatus(
                name="multimodal.image_generation",
                available=ok,
                backend="diffusers-cpu" if ok else None,
                detail=reason,
                requires_download=False,
                install_hint="Unavailable until a XIONA-owned Hoto checkpoint is released.",
            ),
            CapabilityStatus(
                name="multimodal.image_styles",
                available=True,
                backend="style_prompt_compiler",
                detail=f"{len(STYLE_PRESETS)} styles: {', '.join(sorted(STYLE_PRESETS))}",
            ),
        ]

    def health(self) -> HealthReport:
        ok, reason = self.availability()
        return HealthReport(
            component=self.name,
            status="ok" if self._pipes else ("degraded" if ok else "unavailable"),
            details={"available": ok, "detail": reason, "loaded": bool(self._pipes)},
        )
