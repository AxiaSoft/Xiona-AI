"""llama.cpp GGUF inference backend: local CPU/GPU execution with native chat templates."""
from __future__ import annotations

import gc
import threading
import time
from collections.abc import Iterator
from typing import Any

from xiona.contracts import (
    BaseLanguageBackend,
    ChatMessage,
    GenerationParams,
    GenerationResult,
    UsageStats,
)


def _release_heap_to_os() -> None:
    """Return freed glibc arenas to the OS on Linux so RAM gating reflects real free memory."""
    import ctypes
    import sys

    if sys.platform.startswith("linux"):
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass


class LlamaCppBackend(BaseLanguageBackend):
    backend_name = "llama_cpp"

    def __init__(self) -> None:
        self._llm: Any = None
        self._lock = threading.RLock()
        self.model_path: str | None = None
        self.options: dict[str, Any] = {}
        self.model_id: str = "llama-cpp"
        self.last_usage: UsageStats | None = None

    def load(self, model_path: str, **options: Any) -> dict[str, Any]:
        from llama_cpp import Llama

        t0 = time.perf_counter()
        with self._lock:
            self.unload()
            kwargs: dict[str, Any] = {
                "model_path": model_path,
                "n_ctx": int(options.get("n_ctx", 2048)),
                "n_threads": int(options.get("n_threads", 2)),
                "n_batch": int(options.get("n_batch", 128)),
                "n_gpu_layers": int(options.get("n_gpu_layers", 0) or 0),
                "use_mmap": True,
                "use_mlock": False,
                "verbose": bool(options.get("verbose", False)),
                "seed": int(options.get("seed", 42)),
            }
            if options.get("n_threads_batch"):
                kwargs["n_threads_batch"] = int(options["n_threads_batch"])
            self._llm = Llama(**kwargs)
            self.model_path = model_path
            self.model_id = str(options.get("model_id") or self._llm.metadata.get("general.name", "gguf"))
            self.options = kwargs
            return {
                "backend": self.backend_name,
                "model_id": self.model_id,
                "load_seconds": round(time.perf_counter() - t0, 3),
                "n_ctx": kwargs["n_ctx"],
                "n_threads": kwargs["n_threads"],
                "n_gpu_layers": kwargs["n_gpu_layers"],
                "has_native_chat_template": bool(
                    self._llm.metadata.get("tokenizer.chat_template")
                ),
            }

    def unload(self) -> None:
        with self._lock:
            if self._llm is not None:
                close = getattr(self._llm, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
                del self._llm
                self._llm = None
                gc.collect()
                _release_heap_to_os()

    @property
    def is_loaded(self) -> bool:
        return self._llm is not None

    @property
    def n_ctx(self) -> int:
        return int(self.options.get("n_ctx", 2048))

    def tokenize(self, text: str, add_special: bool = False) -> list[int]:
        if self._llm is None:
            raise RuntimeError("No GGUF model is loaded.")
        with self._lock:
            return list(self._llm.tokenize(text.encode("utf-8"), add_bos=add_special, special=True))

    def count_tokens(self, text: str) -> int:
        return len(self.tokenize(text, add_special=False))

    def _params_dict(self, params: GenerationParams) -> dict[str, Any]:
        d: dict[str, Any] = {
            "max_tokens": params.max_tokens,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "repeat_penalty": params.repeat_penalty,
        }
        if params.stop:
            d["stop"] = params.stop
        if params.seed is not None:
            d["seed"] = params.seed
        return d

    def _build_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        t0: float,
        t_first: float | None,
        t_end: float,
    ) -> UsageStats:
        wall = max(t_end - t0, 1e-6)
        prompt_s = max(0.0, (t_first - t0)) if t_first is not None else 0.0
        decode_s = max(1e-6, t_end - t_first) if t_first is not None else wall
        # First token is produced during the prefill->sample transition; remaining tokens are pure decode.
        decode_tokens = max(1, completion_tokens - 1) if completion_tokens > 1 else completion_tokens
        tps = decode_tokens / decode_s if completion_tokens > 0 else 0.0
        prefill_tps = prompt_tokens / prompt_s if prompt_s > 1e-5 and prompt_tokens > 0 else 0.0
        return UsageStats(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_seconds=round(prompt_s, 4),
            generation_seconds=round(decode_s, 4),
            time_to_first_token_seconds=round(prompt_s, 4),
            prefill_tokens_per_second=round(prefill_tps, 2),
            tokens_per_second=round(tps, 2),
        )

    def _prefill_probe(self, t0: float) -> tuple[list[float], Any]:
        """LogitsProcessor hook fired immediately after prefill, before first token sampling."""
        stamp: list[float] = []

        def probe(input_ids, scores):  # noqa: ANN001, ANN201
            if not stamp:
                stamp.append(time.perf_counter())
            return scores

        return stamp, probe

    def generate_messages(
        self,
        messages: list[ChatMessage],
        params: GenerationParams,
        stop_event: Any | None = None,
        model_id: str | None = None,
    ) -> GenerationResult:
        if self._llm is None:
            raise RuntimeError("No GGUF model is loaded.")
        if stop_event is not None and stop_event.is_set():
            return GenerationResult(text="", model_id=model_id or self.model_id, finish_reason="cancelled")
        raw_msgs = [{"role": m.role.value, "content": m.content} for m in messages]
        t0 = time.perf_counter()
        stamp, probe = self._prefill_probe(t0)
        kwargs = self._params_dict(params)
        kwargs["logits_processor"] = [probe]
        with self._lock:
            resp = self._llm.create_chat_completion(messages=raw_msgs, stream=False, **kwargs)
            t_first = stamp[0] if stamp else time.perf_counter()
            t_end = time.perf_counter()
        choice = resp["choices"][0]
        u = resp.get("usage", {})
        usage = self._build_usage(
            int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)), t0, t_first, t_end
        )
        self.last_usage = usage
        fr = choice.get("finish_reason") or "stop"
        if stop_event is not None and stop_event.is_set():
            fr = "cancelled"
        return GenerationResult(
            text=choice["message"].get("content") or "",
            model_id=model_id or self.model_id,
            finish_reason="length" if fr == "length" else ("cancelled" if fr == "cancelled" else "stop"),
            usage=usage,
        )

    def stream_messages(
        self,
        messages: list[ChatMessage],
        params: GenerationParams,
        stop_event: Any | None = None,
    ) -> Iterator[str]:
        if self._llm is None:
            raise RuntimeError("No GGUF model is loaded.")
        raw_msgs = [{"role": m.role.value, "content": m.content} for m in messages]
        t0 = time.perf_counter()
        stamp, probe = self._prefill_probe(t0)
        kwargs = self._params_dict(params)
        kwargs["logits_processor"] = [probe]
        with self._lock:
            stream = self._llm.create_chat_completion(messages=raw_msgs, stream=True, **kwargs)
            n_chunks = 0
            try:
                for chunk in stream:
                    if stop_event is not None and stop_event.is_set():
                        break
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    n_chunks += 1
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content")
                    if piece:
                        yield piece
            finally:
                t_end = time.perf_counter()
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
                total_pos = int(getattr(self._llm, "n_tokens", 0) or 0)
                prompt_n = max(0, total_pos - n_chunks)
                t_first = stamp[0] if stamp else None
                self.last_usage = self._build_usage(prompt_n, n_chunks, t0, t_first, t_end)

    def generate(
        self, prompt: str, params: GenerationParams, stop_event: Any | None = None
    ) -> GenerationResult:
        if self._llm is None:
            raise RuntimeError("No GGUF model is loaded.")
        t0 = time.perf_counter()
        stamp, probe = self._prefill_probe(t0)
        kwargs = self._params_dict(params)
        kwargs["logits_processor"] = [probe]
        with self._lock:
            resp = self._llm.create_completion(prompt=prompt, stream=False, **kwargs)
            t_first = stamp[0] if stamp else time.perf_counter()
            t_end = time.perf_counter()
        choice = resp["choices"][0]
        u = resp.get("usage", {})
        usage = self._build_usage(
            int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)), t0, t_first, t_end
        )
        fr = choice.get("finish_reason") or "stop"
        return GenerationResult(
            text=choice.get("text") or "",
            model_id=self.model_id,
            finish_reason="length" if fr == "length" else "stop",
            usage=usage,
        )

    def stream(
        self, prompt: str, params: GenerationParams, stop_event: Any | None = None
    ) -> Iterator[str]:
        if self._llm is None:
            raise RuntimeError("No GGUF model is loaded.")
        with self._lock:
            stream = self._llm.create_completion(prompt=prompt, stream=True, **self._params_dict(params))
            try:
                for chunk in stream:
                    if stop_event is not None and stop_event.is_set():
                        break
                    piece = chunk["choices"][0].get("text")
                    if piece:
                        yield piece
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
