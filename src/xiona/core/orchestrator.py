"""XIONA AI Core Engine: wires independent engines through typed contracts and an event bus."""
from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from xiona.contracts import (
    CapabilityStatus,
    ChatMessage,
    GenerationParams,
    HealthReport,
    ModelProvenance,
    RetrievedMemory,
    Role,
    UsageStats,
    XionaComponent,
)
from xiona.hardware import HardwareOptimizationEngine
from xiona.inference import ModelManagementSystem
from xiona.language import LanguageProcessingEngine
from xiona.learning import ContinuousLearningEngine
from xiona.memory import LongTermMemoryEngine
from xiona.multilingual import MultilingualProcessingEngine
from xiona.multimodal import (
    ImageGenerationEngine,
    SpeechRecognitionEngine,
    TextToSpeechEngine,
    VisionUnderstandingEngine,
)
from xiona.reasoning import ReasoningEngine
from xiona.security import PathGuard
from .config import XionaSettings
from .events import EventBus
from .registry import ComponentRegistry

logger = logging.getLogger(__name__)


class NoModelAvailableError(RuntimeError):
    pass


@dataclass
class ChatTurnRequest:
    message: str
    session_id: str | None = None
    language: str = "auto"
    params: GenerationParams = field(default_factory=GenerationParams)
    use_memory: bool = True
    memory_kinds: list[str] | None = None
    memory_top_k: int = 5
    approved_for_learning: bool = False
    auto_load_model: bool = True
    system_override: str | None = None


_MEMORY_CONFIRMATIONS: dict[str, str] = {
    "en": "Saved to your approved personal memory: \"{fact}\"",
    "fa": "در حافظه شخصی تأییدشده ذخیره شد: «{fact}»",
    "ar": "تم الحفظ في الذاكرة الشخصية المعتمدة: «{fact}»",
    "de": "Im freigegebenen persönlichen Gedächtnis gespeichert: „{fact}“",
    "fr": "Enregistré dans votre mémoire personnelle approuvée : « {fact} »",
    "es": "Guardado en tu memoria personal aprobada: «{fact}»",
    "zh": "已保存到您批准的个人记忆中：“{fact}”",
    "ja": "承認済みの個人メモリに保存しました：「{fact}」",
    "ko": "승인된 개인 메모리에 저장했습니다: \"{fact}\"",
    "ru": "Сохранено в вашей одобренной личной памяти: «{fact}»",
    "tr": "Onaylanmış kişisel belleğinize kaydedildi: \"{fact}\"",
    "hi": "आपकी स्वीकृत व्यक्तिगत स्मृति में सहेजा गया: \"{fact}\"",
}


class XionaCore(XionaComponent):
    name = "core"

    def __init__(self, settings: XionaSettings) -> None:
        super().__init__()
        self.settings = settings
        self.bus = EventBus()
        self.registry = ComponentRegistry(self.bus)
        self.path_guard = PathGuard(settings.allowed_roots)
        self.path_guard.add_root(settings.artifacts_dir)
        self.path_guard.add_root(settings.checkpoints_dir)

        self.hardware = self.registry.register(HardwareOptimizationEngine(settings))
        self.multilingual = self.registry.register(MultilingualProcessingEngine(settings))
        self.memory = self.registry.register(
            LongTermMemoryEngine(
                settings, batch_size=self.hardware.active_profile.spec.embedding_batch_size
            )
        )
        self.models = self.registry.register(
            ModelManagementSystem(settings, self.hardware, self.memory.db, self.path_guard)
        )
        self.language = self.registry.register(LanguageProcessingEngine())
        self.reasoning = self.registry.register(ReasoningEngine())
        self.learning = self.registry.register(
            ContinuousLearningEngine(
                settings, self.memory, self.multilingual, self.models, self.hardware, self.path_guard
            )
        )
        self.image = self.registry.register(
            ImageGenerationEngine(settings, self.hardware, self.memory.audit, self.path_guard)
        )
        self.stt = self.registry.register(
            SpeechRecognitionEngine(settings, self.hardware, self.memory.audit, self.path_guard)
        )
        self.tts = self.registry.register(TextToSpeechEngine(settings, self.memory.audit))
        self.vision = self.registry.register(
            VisionUnderstandingEngine(settings, self.memory.audit, self.path_guard)
        )
        self._started = False

    async def start(self, auto_load_model: bool = False) -> None:
        if self._started:
            return
        await self.registry.start_all()
        self._started = True
        self._started_at = time.time()
        await self.bus.publish(
            "system.core_started",
            {
                "profile": self.hardware.active_profile.spec.name.value,
                "available_ram_mb": self.hardware.snapshot.memory.available_mb,
            },
        )
        if auto_load_model:
            try:
                await asyncio.to_thread(self.models.auto_load_best)
            except Exception as exc:
                await self.bus.publish("system.autoload_skipped", {"reason": str(exc)})

    async def stop(self) -> None:
        await self.registry.stop_all()
        self._started = False
        await self.bus.publish("system.core_stopped", {})

    # ------------------------------------------------------------------ Chat pipeline
    def _prepare_turn(self, req: ChatTurnRequest) -> dict[str, Any]:
        if not req.message.strip():
            raise ValueError("Message cannot be empty.")
        self.hardware.refresh()
        det = self.multilingual.resolve_language(req.message, req.language)
        lang = det.language if det.language != "und" else "en"
        sid = self.memory.ensure_session(
            req.session_id, title=req.message.strip()[:80], language=lang
        )
        extraction = self.memory.extract_from_user_message(
            req.message, session_id=sid, language=lang
        )
        return {"session_id": sid, "detection": det, "language": lang, "extraction": extraction}

    def _ensure_backend(self, auto_load: bool) -> tuple[Any, str, ModelProvenance]:
        if (self.models.backend is None or not self.models.backend.is_loaded) and auto_load:
            self.models.auto_load_best()
        backend = self.models.backend
        if backend is None or not backend.is_loaded or not self.models.active_model_id:
            installed = [m for m in self.models.list_models() if m.installed]
            hint = (
                "Installed XIONA family checkpoints exceed the current safe RAM budget."
                if installed
                else "No trained XIONA family checkpoint is installed yet. Train a family model from random initialization using a rights-reviewed corpus."
            )
            raise NoModelAvailableError(
                f"No language model is loaded. {hint} XIONA does not fabricate AI replies."
            )
        desc = next((m for m in self.models.list_models() if m.id == self.models.active_model_id), None)
        if desc is None or not self.models._is_xiona_family_checkpoint(desc):
            # Defense in depth for stale/injected runtime state: never generate with a
            # model that fails the same manifest/provenance gate used by list and load.
            self.models.unload_model()
            raise NoModelAvailableError("Only verified XIONA family checkpoints may generate responses.")
        return backend, self.models.active_model_id, desc.provenance

    def _build_context(self, req: ChatTurnRequest, prep: dict[str, Any], backend: Any) -> dict[str, Any]:
        from xiona.contracts import MemoryKind

        sid = prep["session_id"]
        lang = prep["language"]
        query = prep["extraction"]["cleaned_query"] or req.message
        memories: list[RetrievedMemory] = []
        if req.use_memory and req.memory_top_k > 0:
            kinds = [MemoryKind(k) for k in req.memory_kinds] if req.memory_kinds else None
            memories = self.memory.retrieve(query, k=req.memory_top_k, kinds=kinds, session_id=sid)
        st = self.memory.get_short_term(sid)
        max_passes = self.hardware.active_profile.spec.reasoning_passes
        plan_directive, reasoning_steps = self.reasoning.build_directive(query, memories, max_passes)
        lang_directive = (
            req.system_override
            if req.system_override
            else self.multilingual.response_directive(lang)
        )
        profile = self.hardware.active_profile
        n_ctx = int(getattr(backend, "n_ctx", 0) or profile.effective_n_ctx)
        max_new = min(req.params.max_tokens, profile.spec.max_new_tokens)
        params = req.params.model_copy(update={"max_tokens": max_new})
        assembled = self.language.assemble(
            backend=backend,
            user_query=query,
            history=st["messages"],
            language_directive=lang_directive,
            memories=memories,
            session_summary=st["summary"],
            plan_directive=plan_directive,
            n_ctx=n_ctx,
            max_new_tokens=max_new,
        )
        return {
            "assembled": assembled,
            "memories": memories,
            "reasoning_steps": reasoning_steps,
            "params": params,
            "short_term_total": st["total_messages"],
        }

    def _persist_turn(
        self,
        prep: dict[str, Any],
        req: ChatTurnRequest,
        answer: str,
        model_id: str | None,
        usage: dict[str, Any],
        extra_meta: dict[str, Any],
    ) -> tuple[str, str]:
        sid = prep["session_id"]
        uid = self.memory.append_message(
            sid, Role.USER, req.message, language=prep["language"],
            token_count=usage.get("prompt_tokens", 0),
            approved_for_learning=req.approved_for_learning,
        )
        aid = self.memory.append_message(
            sid, Role.ASSISTANT, answer, language=prep["language"],
            token_count=usage.get("completion_tokens", 0),
            model_id=model_id, usage=usage,
            metadata=extra_meta,
            approved_for_learning=req.approved_for_learning,
        )
        return uid, aid

    def _maybe_compact(self, session_id: str) -> dict[str, Any] | None:
        threshold = self.settings.short_term_turns * 2 + 8
        st = self.memory.get_short_term(session_id, limit_messages=1)
        if st["total_messages"] <= threshold:
            return None

        llm_fn = None
        if (
            self.models.backend is not None
            and self.models.backend.backend_name == "llama_cpp"
            and self.models.backend.is_loaded
        ):
            def llm_fn(text: str) -> str:
                res = self.models.backend.generate(
                    "Summarize the key facts, user preferences, and unresolved questions from this "
                    "conversation excerpt in <= 150 words. Preserve exact names and numbers.\n\n" + text,
                    GenerationParams(max_tokens=180, temperature=0.2),
                )
                return res.text

        return self.memory.summarize_session(session_id, llm_summarize=llm_fn)

    def _deterministic_memory_reply(
        self, prep: dict[str, Any], req: ChatTurnRequest, t0: float
    ) -> dict[str, Any] | None:
        """Native-language confirmation for pure explicit memory commands, reusing an existing `prep`.

        Both sync `chat()` and `chat_stream()` share this path. Re-running `_prepare_turn` here would
        create a second (empty) session and re-run fact extraction on every streamed memory command.
        """
        if not (prep["extraction"]["is_memory_command"] and not prep["extraction"]["cleaned_query"]):
            return None
        fact = req.message.strip()
        saved_ids = prep["extraction"]["explicit_saved"]
        mem_obj = self.memory.get_memory(saved_ids[0]) if saved_ids else None
        fact_text = mem_obj["content"] if mem_obj else fact
        lang = prep["language"]
        tmpl = _MEMORY_CONFIRMATIONS.get(lang, _MEMORY_CONFIRMATIONS["en"])
        answer = tmpl.format(fact=fact_text)
        uid, aid = self._persist_turn(
            prep, req, answer, None, {},
            {
                "source": "memory_engine_deterministic_confirmation",
                "memory_ids": saved_ids,
                "provenance": None,
            },
        )
        return {
            "session_id": prep["session_id"], "user_message_id": uid, "message_id": aid,
            "text": answer, "model_id": None, "provenance": None, "finish_reason": "stop",
            "generated_by": "memory_engine (deterministic)",
            "language": lang, "rtl": prep["detection"].rtl,
            "detection": prep["detection"].model_dump(),
            "memories_used": [], "pending_memory_candidates": prep["extraction"]["pending_candidates"],
            "approved_memory_ids": saved_ids, "reasoning_steps": [],
            "usage": {}, "warnings": [], "total_seconds": round(time.perf_counter() - t0, 4),
        }

    def chat(self, req: ChatTurnRequest, stop_event: threading.Event | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        prep = self._prepare_turn(req)
        # Pure explicit memory command ("Remember that X" with no follow-up question) uses a deterministic,
        # native-language confirmation — never wastes LLM tokens or risks small-model paraphrase distortion.
        deterministic = self._deterministic_memory_reply(prep, req, t0)
        if deterministic is not None:
            return deterministic

        backend, model_id, provenance = self._ensure_backend(req.auto_load_model)
        ctx = self._build_context(req, prep, backend)
        assembled = ctx["assembled"]
        if hasattr(backend, "generate_messages"):
            result = backend.generate_messages(
                assembled.messages, ctx["params"], stop_event=stop_event, model_id=model_id
            )
        else:
            from xiona.language.templates import format_prompt

            result = backend.generate(
                format_prompt(assembled.messages), ctx["params"], stop_event=stop_event
            )
        usage = result.usage.model_dump()
        uid, aid = self._persist_turn(
            prep, req, result.text, model_id, usage,
            {
                "provenance": provenance.value,
                "memory_ids": [m.id for m in ctx["memories"]],
                "reasoning_steps": ctx["reasoning_steps"],
            },
        )
        compaction = self._maybe_compact(prep["session_id"])
        out = {
            "session_id": prep["session_id"],
            "user_message_id": uid,
            "message_id": aid,
            "text": result.text,
            "model_id": model_id,
            "provenance": provenance.value,
            "generated_by": f"llm:{self.models.backend.backend_name if self.models.backend else 'unknown'}",
            "finish_reason": result.finish_reason,
            "language": prep["language"],
            "rtl": prep["detection"].rtl,
            "detection": prep["detection"].model_dump(),
            "memories_used": [m.model_dump() for m in ctx["memories"]],
            "pending_memory_candidates": prep["extraction"]["pending_candidates"],
            "approved_memory_ids": prep["extraction"]["explicit_saved"],
            "reasoning_steps": ctx["reasoning_steps"],
            "usage": usage,
            "context": {
                "estimated_prompt_tokens": assembled.estimated_prompt_tokens,
                "max_context_tokens": assembled.max_context_tokens,
                "truncated_messages": assembled.truncated_messages,
                "memory_truncated": assembled.memory_truncated,
            },
            "compaction": compaction,
            "warnings": assembled.warnings,
            "total_seconds": round(time.perf_counter() - t0, 4),
        }
        # Fire-and-forget event on running loop if present.
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.bus.publish("chat.turn_completed", {
                "session_id": prep["session_id"], "message_id": aid, "model_id": model_id,
                "tokens_per_second": usage.get("tokens_per_second", 0),
            }))
        except RuntimeError:
            pass
        return out

    async def chat_stream(
        self, req: ChatTurnRequest, stop_event: threading.Event | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        """Async streaming wrapper yielding typed events; runs blocking backend decode in a worker thread."""
        stop_event = stop_event or threading.Event()
        t0 = time.perf_counter()
        try:
            prep = await asyncio.to_thread(self._prepare_turn, req)
            deterministic = await asyncio.to_thread(self._deterministic_memory_reply, prep, req, t0)
            if deterministic is not None:
                result = deterministic
                yield {"event": "meta", "data": {k: v for k, v in result.items() if k != "text"}}
                yield {"event": "delta", "data": {"text": result["text"]}}
                yield {
                    "event": "done",
                    "data": {
                        "session_id": result["session_id"],
                        "user_message_id": result["user_message_id"],
                        "message_id": result["message_id"],
                        "finish_reason": "stop",
                        "usage": {},
                        "total_seconds": result["total_seconds"],
                    },
                }
                return
            backend, model_id, provenance = await asyncio.to_thread(
                self._ensure_backend, req.auto_load_model
            )
            ctx = await asyncio.to_thread(self._build_context, req, prep, backend)
            assembled = ctx["assembled"]
            meta = {
                "session_id": prep["session_id"],
                "model_id": model_id,
                "provenance": provenance.value,
                "language": prep["language"],
                "rtl": prep["detection"].rtl,
                "detection": prep["detection"].model_dump(),
                "memories_used": [m.model_dump() for m in ctx["memories"]],
                "pending_memory_candidates": prep["extraction"]["pending_candidates"],
                "approved_memory_ids": prep["extraction"]["explicit_saved"],
                "reasoning_steps": ctx["reasoning_steps"],
                "warnings": assembled.warnings,
            }
            yield {"event": "meta", "data": meta}

            queue: asyncio.Queue[Any] = asyncio.Queue()
            loop = asyncio.get_running_loop()
            worker_done = threading.Event()

            def _post(item: tuple[str, Any]) -> None:
                try:
                    loop.call_soon_threadsafe(queue.put_nowait, item)
                except RuntimeError:
                    # Event loop closed while client disconnected; worker still exits via stop_event.
                    pass

            def worker() -> None:
                err: BaseException | None = None
                try:
                    if hasattr(backend, "stream_messages"):
                        gen = backend.stream_messages(assembled.messages, ctx["params"], stop_event)
                    else:
                        from xiona.language.templates import format_prompt

                        gen = backend.stream(format_prompt(assembled.messages), ctx["params"], stop_event)
                    for piece in gen:
                        if stop_event.is_set():
                            break
                        _post(("delta", piece))
                except BaseException as exc:  # propagate to async consumer
                    err = exc
                finally:
                    _post(("end", err))
                    worker_done.set()

            threading.Thread(target=worker, name="xiona-decode", daemon=True).start()
            pieces: list[str] = []
            gen_start = time.perf_counter()
            disconnected = False
            try:
                while True:
                    kind, payload = await queue.get()
                    if kind == "delta":
                        pieces.append(payload)
                        yield {"event": "delta", "data": {"text": payload}}
                    else:
                        if payload is not None:
                            raise payload
                        break
            except (asyncio.CancelledError, GeneratorExit):
                # Browser closed the SSE connection (e.g. Stop button / tab close): signal the worker,
                # join it, drain already-decoded tokens, and STILL persist the partial turn honestly.
                disconnected = True
                stop_event.set()
                await asyncio.shield(asyncio.to_thread(worker_done.wait, 10.0))
                while not queue.empty():
                    k, p = queue.get_nowait()
                    if k == "delta":
                        pieces.append(p)
            gen_wall = time.perf_counter() - gen_start
            answer = "".join(pieces)
            backend_usage: UsageStats | None = getattr(backend, "last_usage", None)
            if backend_usage is not None:
                completion_tokens = backend_usage.completion_tokens
                usage = backend_usage.model_dump()
            else:
                # Fallback for custom backends that do not expose last_usage.
                try:
                    completion_tokens = await asyncio.to_thread(backend.count_tokens, answer)
                    prompt_tokens = assembled.estimated_prompt_tokens
                except Exception:
                    completion_tokens = max(1, len(answer) // 4) if answer else 0
                    prompt_tokens = assembled.estimated_prompt_tokens
                usage = UsageStats(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    generation_seconds=round(gen_wall, 4),
                    tokens_per_second=round(completion_tokens / max(gen_wall, 1e-6), 2),
                ).model_dump()
            finish = "cancelled" if (stop_event.is_set() or disconnected) else (
                "length" if completion_tokens >= ctx["params"].max_tokens else "stop"
            )
            persist = asyncio.to_thread(
                self._persist_turn, prep, req, answer, model_id, usage,
                {"provenance": provenance.value, "memory_ids": [m.id for m in ctx["memories"]],
                 "streamed": True, "finish_reason": finish},
            )
            uid, aid = await (asyncio.shield(persist) if disconnected else persist)
            await asyncio.shield(self.bus.publish("chat.turn_completed", {
                "session_id": prep["session_id"], "message_id": aid, "model_id": model_id,
                "streamed": True, "finish_reason": finish,
            }))
            if disconnected:
                return
            yield {
                "event": "done",
                "data": {
                    "session_id": prep["session_id"], "user_message_id": uid, "message_id": aid,
                    "finish_reason": finish, "usage": usage,
                    "total_seconds": round(time.perf_counter() - t0, 4),
                },
            }
        except (asyncio.CancelledError, GeneratorExit):
            # Client went away before streaming began or during context prep: stop decode if any.
            stop_event.set()
            raise
        except Exception as exc:
            # Never attempt to yield an SSE event after the client has disconnected.
            if stop_event.is_set():
                logger.warning("Stream ended after stop/disconnect: %s: %s", type(exc).__name__, exc)
                return
            yield {"event": "error", "data": {"error": str(exc), "type": type(exc).__name__}}

    def capabilities(self) -> list[CapabilityStatus]:
        return [
            CapabilityStatus(
                name="core.modular_orchestration",
                available=self._started,
                backend="event_bus+typed_contracts",
                detail=f"{len(self.registry.names()) + 1} components (core + {len(self.registry.names())} engines).",
            )
        ]

    def health(self) -> HealthReport:
        return HealthReport(
            component=self.name,
            status="ok" if self._started else "stopped",
            details={
                "components": ["core", *self.registry.names()],
                "network_mode": self.settings.network_mode,
                "auth_enabled": bool(self.settings.api_token),
            },
        )

    def full_capabilities(self) -> list[CapabilityStatus]:
        return [*self.capabilities(), *self.registry.capability_matrix()]

    def full_health(self) -> list[HealthReport]:
        return [self.health(), *self.registry.health_report()]
