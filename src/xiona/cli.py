"""XIONA command-line interface: local server, chat, models, memory, learning, and benchmarks."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from xiona import __version__
from xiona.core.config import XionaSettings
from xiona.contracts import GenerationParams, MemoryKind, MemoryStatus


def _print(data: Any) -> None:
    if isinstance(data, str):
        print(data)
    else:
        print(json.dumps(data, indent=2, ensure_ascii=False, default=str))


async def _with_core(settings: XionaSettings, auto_load: bool, fn) -> int:
    from xiona.core.orchestrator import XionaCore

    core = XionaCore(settings)
    await core.start(auto_load_model=auto_load)
    try:
        return await fn(core) or 0
    finally:
        await core.stop()


def _dispatch() -> None:
    parser = argparse.ArgumentParser(prog="xiona", description="XIONA AI — local adaptive multimodal AI")
    parser.add_argument("--version", action="version", version=f"xiona {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show hardware profile, capabilities, models, and memory stats")

    p_serve = sub.add_parser("serve", help="Run the FastAPI backend + web UI")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.add_argument("--no-autoload", action="store_true")

    p_chat = sub.add_parser("chat", help="Send a single message (or interactive REPL with --repl)")
    p_chat.add_argument("message", nargs="?", default=None)
    p_chat.add_argument("--session", default=None)
    p_chat.add_argument("--lang", default="auto")
    p_chat.add_argument("--max-tokens", type=int, default=256)
    p_chat.add_argument("--temp", type=float, default=0.7)
    p_chat.add_argument("--approve-learning", action="store_true")
    p_chat.add_argument("--repl", action="store_true")
    p_chat.add_argument("--no-memory", action="store_true")

    p_models = sub.add_parser("models", help="Model management")
    msub = p_models.add_subparsers(dest="mcmd", required=True)
    msub.add_parser("list")
    p_mload = msub.add_parser("load")
    p_mload.add_argument("model_id")
    p_mload.add_argument("--ctx", type=int, default=None)
    msub.add_parser("unload")

    p_mem = sub.add_parser("memory", help="Persistent memory management")
    memsub = p_mem.add_subparsers(dest="memcmd", required=True)
    memsub.add_parser("stats")
    p_mlist = memsub.add_parser("list")
    p_mlist.add_argument("--kind", choices=[k.value for k in MemoryKind], default=None)
    p_mlist.add_argument("--status", choices=[s.value for s in MemoryStatus], default=None)
    p_madd = memsub.add_parser("add")
    p_madd.add_argument("content")
    p_madd.add_argument("--kind", default="personal", choices=[k.value for k in MemoryKind])
    p_madd.add_argument("--approve", action="store_true")
    p_msearch = memsub.add_parser("search")
    p_msearch.add_argument("query")
    p_msearch.add_argument("-k", type=int, default=5)
    p_mstat = memsub.add_parser("set-status")
    p_mstat.add_argument("memory_id")
    p_mstat.add_argument("status", choices=[s.value for s in MemoryStatus])
    p_mdel = memsub.add_parser("delete")
    p_mdel.add_argument("memory_id")

    p_learn = sub.add_parser("learn", help="Continuous learning & evaluation")
    lsub = p_learn.add_subparsers(dest="lcmd", required=True)
    lsub.add_parser("build-dataset")
    lsub.add_parser("datasets")
    p_eval = lsub.add_parser("eval")
    p_eval.add_argument("--generation", action="store_true")
    p_ing = lsub.add_parser("ingest")
    p_ing.add_argument("path")
    p_ing.add_argument("--verified", action="store_true")
    p_train = lsub.add_parser("train")
    p_train.add_argument("--dataset", default=None)
    p_train.add_argument("--mode", default="from_scratch", choices=["from_scratch", "full_finetune", "lora"])
    p_train.add_argument("--steps", type=int, default=200)
    p_train.add_argument("--base-model", default=None)
    p_train.add_argument("--vocab-size", type=int, default=4000)
    p_job = lsub.add_parser("job")
    p_job.add_argument("job_id")

    p_family = sub.add_parser("family", help="XIONA-owned from-scratch model family")
    fsub = p_family.add_subparsers(dest="fcmd", required=True)
    fsub.add_parser("list", help="List Xio, Xode, Hoto and Dio implementation status")
    p_finspect = fsub.add_parser("inspect", help="Show one model family's from-scratch policy")
    p_finspect.add_argument("family_id")
    p_fvalidate = fsub.add_parser(
        "validate-corpus", help="Verify a rights-reviewed corpus manifest and file hashes"
    )
    p_fvalidate.add_argument("manifest", type=Path)
    p_ftrain = fsub.add_parser(
        "train", help="Train a bounded Xio/Xode text pilot from random initialization"
    )
    p_ftrain.add_argument("family_id", choices=["xio", "xode"])
    p_ftrain.add_argument("--manifest", type=Path, required=True)
    p_ftrain.add_argument("--output", type=Path, required=True)
    p_ftrain.add_argument("--steps", type=int, default=200)
    p_ftrain.add_argument("--vocab-size", type=int, default=8000)
    p_ftrain.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    p_bench = sub.add_parser("benchmark", help="Run real benchmarks")
    p_bench.add_argument("--out", type=Path, default=None)
    p_bench.add_argument("--no-gguf", action="store_true")
    p_bench.add_argument("--no-nn", action="store_true")

    args = parser.parse_args()

    # Family metadata and corpus preflight are intentionally usable without booting the API,
    # opening a database, loading a model, or downloading anything.
    if args.cmd == "family":
        from xiona.model_families import get_model_family, load_model_families

        if args.fcmd == "list":
            _print(load_model_families())
        elif args.fcmd == "inspect":
            _print(get_model_family(args.family_id))
        elif args.fcmd == "validate-corpus":
            from xiona.corpus_manifest import validate_corpus_manifest

            _print(validate_corpus_manifest(args.manifest))
        elif args.fcmd == "train":
            from xiona.family_training import train_text_family_pilot

            _print(train_text_family_pilot(
                args.family_id,
                args.manifest,
                args.output,
                steps=args.steps,
                vocab_size=args.vocab_size,
                device=args.device,
            ))
        return

    from xiona.core.orchestrator import ChatTurnRequest

    settings = XionaSettings.from_env()

    if args.cmd == "serve":
        import uvicorn
        from xiona.server import create_app

        app = create_app(settings, auto_load_model=not args.no_autoload)
        uvicorn.run(
            app,
            host=args.host or settings.host,
            port=args.port or settings.port,
            log_level="info",
            proxy_headers=True,
        )
        return

    if args.cmd == "benchmark":
        from xiona.benchmarks.runner import run_all, to_markdown

        report = run_all(settings, include_gguf=not args.no_gguf, include_nn=not args.no_nn)
        if args.out:
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Wrote {args.out}")
        else:
            print(to_markdown(report))
        return

    if args.cmd == "status":
        async def do_status(core: XionaCore) -> None:
            core.hardware.refresh()
            _print({
                "version": __version__,
                "profile": core.hardware.active_profile.model_dump(),
                "hardware": core.hardware.snapshot.model_dump(),
                "models": core.models.status(),
                "memory": core.memory.stats(),
                "capabilities": [c.model_dump() for c in core.full_capabilities()],
            })
        sys.exit(asyncio.run(_with_core(settings, False, do_status)))

    if args.cmd == "chat":
        async def do_chat(core: XionaCore) -> None:
            sid = args.session
            if args.repl or args.message is None:
                print("XIONA interactive chat (Ctrl+D or /exit to quit, /new for new session)")
                while True:
                    try:
                        line = input("\nyou> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        print()
                        break
                    if not line or line == "/exit":
                        break
                    if line == "/new":
                        sid = None
                        continue
                    req = ChatTurnRequest(
                        message=line, session_id=sid, language=args.lang,
                        params=GenerationParams(max_tokens=args.max_tokens, temperature=args.temp),
                        use_memory=not args.no_memory, approved_for_learning=args.approve_learning,
                    )
                    print("xiona> ", end="", flush=True)
                    async for ev in core.chat_stream(req):
                        if ev["event"] == "meta":
                            sid = ev["data"]["session_id"]
                        elif ev["event"] == "delta":
                            print(ev["data"]["text"], end="", flush=True)
                        elif ev["event"] == "error":
                            print(f"\n[error] {ev['data']['error']}")
                        elif ev["event"] == "done":
                            u = ev["data"]["usage"]
                            print(f"\n[{ev['data']['finish_reason']} | {u.get('tokens_per_second', 0)} tok/s | session={sid}]")
            else:
                req = ChatTurnRequest(
                    message=args.message, session_id=sid, language=args.lang,
                    params=GenerationParams(max_tokens=args.max_tokens, temperature=args.temp),
                    use_memory=not args.no_memory, approved_for_learning=args.approve_learning,
                )
                _print(await asyncio.to_thread(core.chat, req))
        sys.exit(asyncio.run(_with_core(settings, False, do_chat)))

    if args.cmd == "models":
        async def do_models(core: XionaCore) -> None:
            if args.mcmd == "list":
                _print([m.model_dump() for m in core.models.list_models()])
            elif args.mcmd == "load":
                _print(await asyncio.to_thread(core.models.load_model, args.model_id, args.ctx))
            elif args.mcmd == "unload":
                _print({"unloaded": await asyncio.to_thread(core.models.unload_model)})
        sys.exit(asyncio.run(_with_core(settings, False, do_models)))

    if args.cmd == "memory":
        async def do_mem(core: XionaCore) -> None:
            m = core.memory
            if args.memcmd == "stats":
                _print(m.stats())
            elif args.memcmd == "list":
                _print(m.list_memories(
                    kind=MemoryKind(args.kind) if args.kind else None,
                    status=MemoryStatus(args.status) if args.status else None,
                ))
            elif args.memcmd == "add":
                st = MemoryStatus.APPROVED if args.approve else None
                mid = m.remember(args.content, MemoryKind(args.kind), status=st)
                _print(m.get_memory(mid))
            elif args.memcmd == "search":
                _print([r.model_dump() for r in m.retrieve(args.query, k=args.k)])
            elif args.memcmd == "set-status":
                _print({"updated": m.set_status(args.memory_id, MemoryStatus(args.status))})
            elif args.memcmd == "delete":
                _print({"deleted": m.forget(args.memory_id)})
        sys.exit(asyncio.run(_with_core(settings, False, do_mem)))

    if args.cmd == "learn":
        async def do_learn(core: XionaCore) -> None:
            l = core.learning
            if args.lcmd == "build-dataset":
                _print(await asyncio.to_thread(l.datasets.build))
            elif args.lcmd == "datasets":
                _print(l.datasets.list_datasets())
            elif args.lcmd == "eval":
                _print(await asyncio.to_thread(l.run_evaluations, args.generation))
            elif args.lcmd == "ingest":
                _print(await asyncio.to_thread(l.documents.ingest, args.path, args.verified))
            elif args.lcmd == "train":
                jid = l.start_training_job(
                    dataset_version=args.dataset, mode=args.mode, steps=args.steps,
                    vocab_size=args.vocab_size, base_model_id=args.base_model,
                )
                print(f"Started training job {jid}; polling until completion...")
                seen_step = 0
                while True:
                    job = await asyncio.to_thread(l.get_job, jid)
                    if job and job.get("progress"):
                        last = job["progress"][-1]
                        if last["step"] > seen_step:
                            print(f"  step {last['step']}: train_loss={last['train_loss']} val_loss={last['val_loss']}", flush=True)
                            seen_step = last["step"]
                    if job and job["status"] in ("completed", "failed", "cancelled"):
                        _print({"status": job["status"], "error": job.get("error"), "result": job.get("result")})
                        break
                    await asyncio.sleep(1.0)
            elif args.lcmd == "job":
                _print(l.get_job(args.job_id))
        sys.exit(asyncio.run(_with_core(settings, False, do_learn)))


def main() -> None:
    try:
        _dispatch()
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)
    except (PermissionError, FileNotFoundError, KeyError, ValueError, MemoryError, RuntimeError) as exc:
        msg = str(exc).strip("'") if isinstance(exc, KeyError) else str(exc)
        print(f"error [{type(exc).__name__}]: {msg}", file=sys.stderr)
        sys.exit(2 if isinstance(exc, PermissionError) else 1)


if __name__ == "__main__":
    main()
