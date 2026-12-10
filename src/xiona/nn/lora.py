"""Real Low-Rank Adaptation (LoRA) for parameter-efficient fine-tuning of XionaTransformer."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import XionaTransformer


class LoRALinear(nn.Module):
    def __init__(
        self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be > 0")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.zeros((rank, base.in_features)))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.merged = False
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self.merged:
            return base_out
        delta = (self.dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
        return base_out + delta * self.scaling

    def merge(self) -> None:
        if not self.merged:
            self.base.weight.data += (self.lora_B @ self.lora_A) * self.scaling
            self.merged = True

    def unmerge(self) -> None:
        if self.merged:
            self.base.weight.data -= (self.lora_B @ self.lora_A) * self.scaling
            self.merged = False


DEFAULT_TARGETS = ("q_proj", "v_proj")


def inject_lora(
    model: XionaTransformer,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
    target_modules: tuple[str, ...] = DEFAULT_TARGETS,
) -> dict[str, Any]:
    total_before = model.parameter_count()
    for p in model.parameters():
        p.requires_grad = False
    replaced = 0
    for module_name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_modules:
                setattr(
                    module,
                    child_name,
                    LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
                )
                replaced += 1
    if replaced == 0:
        raise ValueError(f"No target Linear modules matched {target_modules}")
    trainable = model.parameter_count(trainable_only=True)
    return {
        "replaced_layers": replaced,
        "total_unique_params": total_before,
        "trainable_params": trainable,
        "trainable_fraction": round(trainable / max(total_before, 1), 6),
        "rank": rank,
        "alpha": alpha,
    }


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    own = model.state_dict()
    filtered = {k: v for k, v in state.items() if k in own and "lora_" in k}
    model.load_state_dict(filtered, strict=False)


def merge_and_strip_lora(model: XionaTransformer) -> XionaTransformer:
    """Merge LoRA deltas into base Linear weights so checkpoint saves as a standard XionaTransformer."""
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                child.merge()
                for p in child.base.parameters():
                    p.requires_grad = True
                setattr(module, child_name, child.base)
    for p in model.parameters():
        p.requires_grad = True
    return model
