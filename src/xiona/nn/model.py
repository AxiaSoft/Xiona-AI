"""XIONA-native decoder-only Transformer architecture (PyTorch).

Design: pre-norm RMSNorm, Rotary Position Embeddings (RoPE), Grouped-Query Attention (GQA),
SwiGLU feed-forward blocks, optional tied input/output embeddings, and incremental KV-cache
decoding. Can be initialized from random weights (XIONA_FROM_SCRATCH) or fine-tuned.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field


class XionaTransformerConfig(BaseModel):
    model_type: str = "xiona_transformer"
    vocab_size: int = 8000
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 704
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 2
    eos_token_id: int = 3

    def validate_arch(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads (GQA)")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("Head dimension must be even for RoPE")


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def precompute_rope_frequencies(
    head_dim: int, max_seq_len: int, theta: float = 10000.0, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: XionaTransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)
        self.dropout = cfg.dropout
        # Set to True during ONNX prefill tracing so is_causal is a static Python bool.
        self.export_causal: bool | None = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v) if use_cache else None

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        # PyTorch SDPA dispatches to FlashAttention-2 / memory-efficient / AVX512 CPU kernels.
        # Causal masking: during prefill (seq_len > 1) is_causal=True; single-token decode attends to full cache.
        causal_flag = self.export_causal if self.export_causal is not None else (seq_len > 1)
        attn = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=bool(causal_flag) if not torch.jit.is_tracing() else True,
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn), new_kv


class SwiGLU(nn.Module):
    def __init__(self, cfg: XionaTransformerConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: XionaTransformerConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        h, new_kv = self.attn(self.attn_norm(x), cos, sin, past_kv, use_cache)
        x = x + h
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_kv


class XionaTransformer(nn.Module):
    def __init__(self, cfg: XionaTransformerConfig) -> None:
        super().__init__()
        cfg.validate_arch()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_token_id)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight
        self.dropout = nn.Dropout(cfg.dropout)
        head_dim = cfg.d_model // cfg.n_heads
        cos, sin = precompute_rope_frequencies(head_dim, cfg.max_seq_len + 2048, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)
        # Scaled residual init (GPT-2 / LLaMA style) for stable deep training.
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def parameter_count(self, trainable_only: bool = False) -> int:
        # Count unique parameter tensors (tied embeddings counted once).
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if trainable_only and not p.requires_grad:
                continue
            if id(p) in seen:
                continue
            seen.add(id(p))
            total += p.numel()
        return total

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        position_offset: int | None = None,
    ) -> dict[str, Any]:
        bsz, seq_len = input_ids.shape
        if position_offset is None:
            position_offset = past_key_values[0][0].shape[2] if past_key_values else 0
        if not torch.jit.is_tracing() and position_offset + seq_len > self.rope_cos.shape[0]:
            raise ValueError(
                f"Sequence position {position_offset + seq_len} exceeds RoPE table "
                f"({self.rope_cos.shape[0]})."
            )
        cos = self.rope_cos[position_offset : position_offset + seq_len].to(torch.float32)
        sin = self.rope_sin[position_offset : position_offset + seq_len].to(torch.float32)
        x = self.dropout(self.tok_embeddings(input_ids))
        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for i, layer in enumerate(self.layers):
            past = past_key_values[i] if past_key_values is not None else None
            x, kv = layer(x, cos, sin, past, use_cache)
            if use_cache and kv is not None:
                new_kvs.append(kv)
        x = self.norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, self.cfg.vocab_size),
                targets.view(-1),
                ignore_index=-100,
            )
        return {"logits": logits, "loss": loss, "past_key_values": new_kvs if use_cache else None}

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        eos_token_id: int | None = None,
        stop_token_ids: list[int] | None = None,
        stop_event: Any | None = None,
    ):
        """Yield generated token IDs incrementally using KV-cache decoding."""
        self.eval()
        device = input_ids.device
        eos_id = self.cfg.eos_token_id if eos_token_id is None else eos_token_id
        terminal_ids = {eos_id, *(stop_token_ids or [])}
        out = self(input_ids, use_cache=True)
        past = out["past_key_values"]
        next_logits = out["logits"][:, -1, :].float()
        generated: list[int] = input_ids[0].tolist()
        available = max(0, self.cfg.max_seq_len - input_ids.shape[1])

        for step in range(min(max_new_tokens, available)):
            if stop_event is not None and stop_event.is_set():
                return
            logits = next_logits.clone()
            if repeat_penalty != 1.0 and generated:
                seen = torch.tensor(list(set(generated[-128:])), device=device, dtype=torch.long)
                vals = logits[0, seen]
                logits[0, seen] = torch.where(vals < 0, vals * repeat_penalty, vals / repeat_penalty)
            if temperature <= 1e-5:
                next_id = torch.argmax(logits, dim=-1)
            else:
                logits = logits / temperature
                if top_k > 0:
                    kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[..., -1, None]
                    logits = torch.where(logits < kth, torch.full_like(logits, -float("inf")), logits)
                if top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                    probs = F.softmax(sorted_logits, dim=-1)
                    cum = torch.cumsum(probs, dim=-1)
                    mask = cum - probs > top_p
                    sorted_logits = sorted_logits.masked_fill(mask, -float("inf"))
                    logits = torch.full_like(logits, -float("inf")).scatter(-1, sorted_idx, sorted_logits)
                probs = F.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1).squeeze(-1)
            token = int(next_id.item())
            generated.append(token)
            if token in terminal_ids:
                return
            yield token
            if step + 1 < min(max_new_tokens, available):
                out = self(next_id.view(1, 1), past_key_values=past, use_cache=True)
                past = out["past_key_values"]
                next_logits = out["logits"][:, -1, :].float()

    def save_checkpoint(self, directory: Path, extra_metadata: dict[str, Any] | None = None) -> Path:
        from safetensors.torch import save_file

        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(self.cfg.model_dump_json(indent=2), encoding="utf-8")
        state = {k: v.contiguous() for k, v in self.state_dict().items()}
        # Remove duplicate tied weight for safetensors (it rejects shared tensors).
        if self.cfg.tie_embeddings and "lm_head.weight" in state:
            del state["lm_head.weight"]
        save_file(state, str(directory / "model.safetensors"))
        if extra_metadata is not None:
            (directory / "xiona_model.json").write_text(
                json.dumps(extra_metadata, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return directory

    @classmethod
    def load_checkpoint(cls, directory: Path, device: str = "cpu") -> "XionaTransformer":
        from safetensors.torch import load_file

        cfg = XionaTransformerConfig(**json.loads((directory / "config.json").read_text("utf-8")))
        model = cls(cfg)
        st_path = directory / "model.safetensors"
        if st_path.is_file():
            state = load_file(str(st_path), device=device)
        else:
            state = torch.load(directory / "model.pt", map_location=device, weights_only=True)
            if "model_state" in state:
                state = state["model_state"]
        incompatible = model.load_state_dict(state, strict=False)
        allowed_missing = {"lm_head.weight"} if cfg.tie_embeddings else set()
        unexpected_missing = set(incompatible.missing_keys) - allowed_missing
        if unexpected_missing or incompatible.unexpected_keys:
            raise ValueError(
                f"Checkpoint state mismatch in {directory}: "
                f"missing={sorted(unexpected_missing)}, unexpected={sorted(incompatible.unexpected_keys)}"
            )
        model.to(device)
        model.eval()
        return model
