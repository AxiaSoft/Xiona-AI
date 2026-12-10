"""XIONA-native PyTorch & ONNX Runtime inference backends for XionaTransformer checkpoints."""
from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from xiona.contracts import (
    BaseLanguageBackend,
    ChatMessage,
    GenerationParams,
    GenerationResult,
    UsageStats,
)


class TorchXionaBackend(BaseLanguageBackend):
    backend_name = "torch_xiona"

    def __init__(self) -> None:
        self._model: Any = None
        self._tok: Any = None
        self._lock = threading.RLock()
        self.model_path: str | None = None
        self.model_id: str = "xiona-transformer"
        self.last_usage: UsageStats | None = None
        self.device = "cpu"

    def load(self, model_path: str, **options: Any) -> dict[str, Any]:
        import torch
        from xiona.nn import XionaTokenizer, XionaTransformer

        directory = Path(model_path)
        t0 = time.perf_counter()
        with self._lock:
            self.unload()
            threads = int(options.get("n_threads", 1))
            torch.set_num_threads(max(1, threads))
            int8_path = directory / "model_int8.pt"
            if (directory / "model.safetensors").is_file() or (directory / "model.pt").is_file():
                self._model = XionaTransformer.load_checkpoint(directory, device="cpu")
            elif int8_path.is_file():
                from xiona.nn.model import XionaTransformerConfig

                cfg = XionaTransformerConfig(
                    **json.loads((directory / "config.json").read_text("utf-8"))
                )
                base = XionaTransformer(cfg)
                qmodel = torch.ao.quantization.quantize_dynamic(base, {torch.nn.Linear}, dtype=torch.qint8)
                blob = torch.load(int8_path, map_location="cpu", weights_only=False)
                qmodel.load_state_dict(blob["model_state"], strict=False)
                qmodel.eval()
                self._model = qmodel
            else:
                raise FileNotFoundError(f"No XIONA weights found in {directory}")
            self._tok = XionaTokenizer.load(directory)
            manifest_p = directory / "xiona_model.json"
            if manifest_p.is_file():
                self.model_id = json.loads(manifest_p.read_text("utf-8")).get("model_id", self.model_id)
            self.model_path = str(directory)
            return {
                "backend": self.backend_name,
                "model_id": self.model_id,
                "load_seconds": round(time.perf_counter() - t0, 3),
                "n_ctx": self._model.cfg.max_seq_len,
                "parameters": self._model.parameter_count(),
                "quantized": int8_path.is_file() and not (directory / "model.safetensors").is_file(),
            }

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tok = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def n_ctx(self) -> int:
        return int(self._model.cfg.max_seq_len) if self._model is not None else 0

    def tokenize(self, text: str, add_special: bool = False) -> list[int]:
        if self._tok is None:
            raise RuntimeError("No XIONA model is loaded.")
        return self._tok.encode(text, add_special=add_special)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text))

    def _stream_ids(
        self, prompt: str, params: GenerationParams, stop_event: Any | None
    ) -> Iterator[tuple[str, int]]:
        import torch

        ids = [self._tok.bos_id] + self._tok.encode(prompt, add_special=False)
        # Clamp to model context window.
        ids = ids[-max(1, self.n_ctx - 1) :]
        input_ids = torch.tensor([ids], dtype=torch.long)
        gen = self._model.generate(
            input_ids,
            max_new_tokens=params.max_tokens,
            temperature=params.temperature,
            top_p=params.top_p,
            top_k=params.top_k,
            repeat_penalty=params.repeat_penalty,
            eos_token_id=self._tok.eos_id,
            stop_token_ids=[self._tok.im_end_id],
            stop_event=stop_event,
        )
        out_ids: list[int] = []
        prev_text = ""
        t0 = time.perf_counter()
        t_first: float | None = None
        try:
            for tid in gen:
                if t_first is None:
                    t_first = time.perf_counter()
                out_ids.append(tid)
                # Decode full prefix and emit suffix so multibyte UTF-8 chars never split mid-codepoint.
                full = self._tok.decode(out_ids, skip_special=True)
                if len(full) > len(prev_text):
                    delta = full[len(prev_text) :]
                    prev_text = full
                    yield delta, tid
                    if params.stop and any(s in prev_text for s in params.stop):
                        return
        finally:
            t_end = time.perf_counter()
            wall = max(t_end - t0, 1e-6)
            ttft = max(0.0, (t_first - t0)) if t_first is not None else wall
            decode_s = max(1e-6, t_end - t_first) if t_first is not None else wall
            n_gen = len(out_ids)
            dec_n = max(1, n_gen - 1) if n_gen > 1 else n_gen
            self.last_usage = UsageStats(
                prompt_tokens=len(ids),
                completion_tokens=n_gen,
                total_tokens=len(ids) + n_gen,
                prompt_seconds=round(ttft, 4),
                generation_seconds=round(decode_s, 4),
                time_to_first_token_seconds=round(ttft, 4),
                prefill_tokens_per_second=round(len(ids) / max(ttft, 1e-5), 2),
                tokens_per_second=round(dec_n / decode_s, 2) if n_gen else 0.0,
            )

    def generate(
        self, prompt: str, params: GenerationParams, stop_event: Any | None = None
    ) -> GenerationResult:
        if self._model is None:
            raise RuntimeError("No XIONA model is loaded.")
        t0 = time.perf_counter()
        prompt_n = self.count_tokens(prompt) + 1
        pieces: list[str] = []
        n_gen = 0
        with self._lock:
            for delta, _ in self._stream_ids(prompt, params, stop_event):
                pieces.append(delta)
                n_gen += 1
        wall = time.perf_counter() - t0
        text = "".join(pieces)
        if params.stop:
            for s in params.stop:
                idx = text.find(s)
                if idx != -1:
                    text = text[:idx]
        cancelled = bool(stop_event is not None and stop_event.is_set())
        return GenerationResult(
            text=text,
            model_id=self.model_id,
            finish_reason="cancelled" if cancelled else ("length" if n_gen >= params.max_tokens else "stop"),
            usage=UsageStats(
                prompt_tokens=prompt_n,
                completion_tokens=n_gen,
                total_tokens=prompt_n + n_gen,
                generation_seconds=round(wall, 4),
                tokens_per_second=round(n_gen / max(wall, 1e-6), 2),
            ),
        )

    def stream(
        self, prompt: str, params: GenerationParams, stop_event: Any | None = None
    ) -> Iterator[str]:
        if self._model is None:
            raise RuntimeError("No XIONA model is loaded.")
        emitted = ""
        with self._lock:
            for delta, _ in self._stream_ids(prompt, params, stop_event):
                if params.stop and any(s in emitted + delta for s in params.stop):
                    remaining = emitted + delta
                    cut = min(remaining.find(s) for s in params.stop if s in remaining)
                    tail = remaining[len(emitted) : cut]
                    if tail:
                        yield tail
                    return
                emitted += delta
                yield delta

    def generate_messages(
        self,
        messages: list[ChatMessage],
        params: GenerationParams,
        stop_event: Any | None = None,
        model_id: str | None = None,
    ) -> GenerationResult:
        from xiona.language.templates import format_prompt

        stop_params = params.model_copy(
            update={
                "stop": list(
                    dict.fromkeys([*params.stop, "<|im_end|>", "<|im_start|>", "<|user|>", "<|system|>"])
                )
            }
        )
        res = self.generate(format_prompt(messages, "xiona_chatml"), stop_params, stop_event)
        if model_id:
            res.model_id = model_id
        return res

    def stream_messages(
        self,
        messages: list[ChatMessage],
        params: GenerationParams,
        stop_event: Any | None = None,
    ) -> Iterator[str]:
        from xiona.language.templates import format_prompt

        stop_params = params.model_copy(
            update={
                "stop": list(
                    dict.fromkeys([*params.stop, "<|im_end|>", "<|im_start|>", "<|user|>", "<|system|>"])
                )
            }
        )
        yield from self.stream(format_prompt(messages, "xiona_chatml"), stop_params, stop_event)


class OnnxXionaBackend(BaseLanguageBackend):
    """ONNX Runtime backend for exported XionaTransformer graphs (prefill recomputation per step)."""

    backend_name = "onnxruntime_xiona"

    def __init__(self) -> None:
        self._sess: Any = None
        self._cfg: Any = None
        self._tok: Any = None
        self._lock = threading.RLock()
        self.model_id: str = "xiona-onnx"

    def load(self, model_path: str, **options: Any) -> dict[str, Any]:
        import json
        import onnxruntime as ort
        from xiona.nn import XionaTokenizer
        from xiona.nn.model import XionaTransformerConfig

        p = Path(model_path)
        directory = p if p.is_dir() else p.parent
        onnx_file = p if p.suffix == ".onnx" else (
            directory / "model.int8.onnx"
            if (directory / "model.int8.onnx").is_file()
            else directory / "model.onnx"
        )
        if not onnx_file.is_file():
            raise FileNotFoundError(f"No ONNX graph found at {onnx_file}")
        t0 = time.perf_counter()
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(options.get("n_threads", 1)))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(str(onnx_file), sess_options=so, providers=["CPUExecutionProvider"])
        self._cfg = XionaTransformerConfig(**json.loads((directory / "config.json").read_text("utf-8")))
        self._tok = XionaTokenizer.load(directory)
        manifest_p = directory / "xiona_model.json"
        if manifest_p.is_file():
            self.model_id = json.loads(manifest_p.read_text("utf-8")).get("model_id", self.model_id) + ":onnx"
        return {
            "backend": self.backend_name,
            "model_id": self.model_id,
            "graph": str(onnx_file),
            "load_seconds": round(time.perf_counter() - t0, 3),
            "n_ctx": self._cfg.max_seq_len,
        }

    def unload(self) -> None:
        self._sess = None

    @property
    def is_loaded(self) -> bool:
        return self._sess is not None

    @property
    def n_ctx(self) -> int:
        return int(self._cfg.max_seq_len) if self._cfg else 0

    def tokenize(self, text: str, add_special: bool = False) -> list[int]:
        if self._tok is None:
            raise RuntimeError("No ONNX model loaded.")
        return self._tok.encode(text, add_special=add_special)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text))

    def _next_token(self, ids: list[int], params: GenerationParams) -> int:
        import numpy as np

        window = ids[-self.n_ctx :]
        arr = np.asarray([window], dtype=np.int64)
        logits = self._sess.run(["logits"], {"input_ids": arr})[0][0, -1].astype(np.float64)
        if params.repeat_penalty != 1.0:
            for tid in set(window[-128:]):
                logits[tid] = logits[tid] * params.repeat_penalty if logits[tid] < 0 else logits[tid] / params.repeat_penalty
        if params.temperature <= 1e-5:
            return int(np.argmax(logits))
        logits /= params.temperature
        if params.top_k > 0:
            kth = np.partition(logits, -params.top_k)[-params.top_k]
            logits[logits < kth] = -np.inf
        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)
        if params.top_p < 1.0:
            order = np.argsort(-probs)
            cum = np.cumsum(probs[order])
            cutoff = np.searchsorted(cum, params.top_p) + 1
            keep = order[:cutoff]
            mask = np.zeros_like(probs)
            mask[keep] = probs[keep]
            probs = mask / mask.sum()
        return int(np.random.choice(len(probs), p=probs))

    def generate(
        self, prompt: str, params: GenerationParams, stop_event: Any | None = None
    ) -> GenerationResult:
        if self._sess is None:
            raise RuntimeError("No ONNX model loaded.")
        t0 = time.perf_counter()
        ids = [self._tok.bos_id] + self._tok.encode(prompt, add_special=False)
        prompt_n = len(ids)
        gen_ids: list[int] = []
        with self._lock:
            for _ in range(min(params.max_tokens, max(0, self.n_ctx - prompt_n))):
                if stop_event is not None and stop_event.is_set():
                    break
                tid = self._next_token(ids, params)
                if tid == self._tok.eos_id:
                    break
                ids.append(tid)
                gen_ids.append(tid)
        wall = time.perf_counter() - t0
        text = self._tok.decode(gen_ids, skip_special=True)
        return GenerationResult(
            text=text,
            model_id=self.model_id,
            finish_reason="stop",
            usage=UsageStats(
                prompt_tokens=prompt_n,
                completion_tokens=len(gen_ids),
                total_tokens=prompt_n + len(gen_ids),
                generation_seconds=round(wall, 4),
                tokens_per_second=round(len(gen_ids) / max(wall, 1e-6), 2),
            ),
        )

    def stream(
        self, prompt: str, params: GenerationParams, stop_event: Any | None = None
    ) -> Iterator[str]:
        res = self.generate(prompt, params, stop_event)
        if res.text:
            yield res.text
