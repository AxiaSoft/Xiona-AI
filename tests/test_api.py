from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xiona.server import create_app

REAL_GGUF = Path.home() / ".cache" / "xiona" / "models" / "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"


@pytest.fixture()
def client(settings):
    app = create_app(settings, auto_load_model=False)
    with TestClient(app) as c:
        yield c


def test_status_and_honest_capabilities_without_model(client):
    st = client.get("/api/v1/system/status")
    assert st.status_code == 200
    body = st.json()
    assert body["models"]["active_model_id"] is None
    caps = client.get("/api/v1/system/capabilities").json()["capabilities"]
    loaded_cap = next(c for c in caps if c["name"] == "inference.model_loaded")
    assert loaded_cap["available"] is False
    assert "No models installed" in loaded_cap["detail"]


def test_chat_without_model_returns_503_never_fakes(client):
    r = client.post("/api/v1/chat", json={"message": "What is the capital of France?"})
    assert r.status_code == 503
    body = r.json()
    assert body["code"] == "no_model_available"
    assert "does not fabricate" in body["detail"]


def test_explicit_memory_command_works_without_llm_via_sse(client):
    with client.stream(
        "POST", "/api/v1/chat/stream", json={"message": "Remember that my callsign is Falcon-7."}
    ) as resp:
        assert resp.status_code == 200
        raw = "".join(resp.iter_text())
    assert "Falcon-7" in raw
    assert "done" in raw
    mems = client.get("/api/v1/memories?kind=personal&status=approved").json()["memories"]
    assert len(mems) == 1
    assert "Falcon-7" in mems[0]["content"]
    # Regression: SSE memory path must NOT run _prepare_turn twice (which left an empty ghost session).
    events: dict[str, dict] = {}
    blocks = [b for b in raw.strip().split("\n\n") if b.strip()]
    for b in blocks:
        ev_name = ""
        payload: dict = {}
        for ln in b.splitlines():
            if ln.startswith("event:"):
                ev_name = ln.split(":", 1)[1].strip()
            elif ln.startswith("data:"):
                payload = json.loads(ln.split(":", 1)[1].strip())
        if ev_name:
            events[ev_name] = payload
    sessions = client.get("/api/v1/sessions").json()["sessions"]
    assert len(sessions) == 1, sessions
    assert sessions[0]["message_count"] == 2
    assert events["meta"]["session_id"] == events["done"]["session_id"] == sessions[0]["id"]


def test_auth_bearer_enforced_when_configured(settings):
    secured = replace(settings, api_token="s3cr3t-token")
    app = create_app(secured, auto_load_model=False)
    with TestClient(app) as c:
        assert c.get("/api/v1/system/status").status_code == 401
        assert c.get("/api/v1/system/status", headers={"Authorization": "Bearer wrong"}).status_code == 401
        ok = c.get("/api/v1/system/status", headers={"Authorization": "Bearer s3cr3t-token"})
        assert ok.status_code == 200


def test_path_violation_and_external_model_actions_are_blocked(client, settings):
    r = client.post("/api/v1/learning/documents/ingest-path", json={"path": "/etc/hostname"})
    assert r.status_code == 403

    # Model provenance policy is independent of network mode or user consent.
    r_download = client.post(
        "/api/v1/models/download",
        json={"catalog_id": "third-party-model", "confirm_online": True},
    )
    assert r_download.status_code == 403
    assert "Third-party model downloads are disabled" in r_download.json()["detail"]

    r_register = client.post(
        "/api/v1/models/register", json={"path": "/tmp/model.gguf"}
    )
    assert r_register.status_code == 403
    assert "External model registration is disabled" in r_register.json()["detail"]


def test_multimodal_unavailable_returns_honest_503(client):
    r = client.post("/api/v1/multimodal/image", json={"prompt": "a cat"})
    assert r.status_code == 503
    assert "unavailable" in r.json()["detail"].lower()

    # Edit-image upload helper validates extension and stores inside PathGuard-allowed data/uploads.
    png_1x1 = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
    )
    up = client.post("/api/v1/multimodal/upload-image", files={"file": ("base.png", png_1x1, "image/png")})
    assert up.status_code == 200
    assert up.json()["path"].endswith(".png")
    bad = client.post(
        "/api/v1/multimodal/upload-image", files={"file": ("evil.exe", b"MZ...", "application/octet-stream")}
    )
    assert bad.status_code == 422


def test_full_approved_learning_to_native_inference_cycle(client):
    # 1. Verify knowledge (PII redacted) via API
    for i in range(6):
        r = client.post(
            "/api/v1/learning/knowledge-update",
            json={
                "title": f"Spec {i}",
                "text": f"Module Alpha-{i} operates at voltage level {3 + i} volts with nominal thermal design.",
                "verified": True,
            },
        )
        assert r.status_code == 200
    ds = client.post("/api/v1/learning/datasets/build", json={}).json()
    assert ds["sample_count"] == 6

    # 2. Train tiny XIONA model from scratch (real backprop) via API
    tr = client.post(
        "/api/v1/learning/train",
        json={
            "dataset_version": ds["version"],
            "mode": "from_scratch",
            "steps": 8,
            "vocab_size": 600,
            "learning_rate": 0.003,
            "arch_overrides": {"d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "d_ff": 128, "max_seq_len": 64},
        },
    )
    assert tr.status_code == 200
    jid = tr.json()["job_id"]
    deadline = time.time() + 60
    while time.time() < deadline:
        job = client.get(f"/api/v1/learning/jobs/{jid}").json()
        if job["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.25)
    assert job["status"] == "completed", job.get("error")
    assert job["result"]["promotion_gate"]["passed"] is True
    mid = job["result"]["registered_model_id"]
    assert mid

    # 3. Load the newly registered XIONA_FROM_SCRATCH model and generate real output
    models = client.get("/api/v1/models").json()["models"]
    desc = next(m for m in models if m["id"] == mid)
    assert desc["provenance"] == "XIONA_FROM_SCRATCH"
    lr = client.post(f"/api/v1/models/load/{mid}", json={})
    assert lr.status_code == 200
    chat = client.post(
        "/api/v1/chat",
        json={"message": "Module Alpha-1 voltage?", "params": {"max_tokens": 16, "temperature": 0.0}},
    )
    assert chat.status_code == 200
    body = chat.json()
    assert body["provenance"] == "XIONA_FROM_SCRATCH"
    assert isinstance(body["text"], str)

    # 4. Export ONNX + INT8 via API
    ex = client.post("/api/v1/models/export-onnx", json={"model_id": mid, "quantize_int8": True})
    assert ex.status_code == 200
    assert ex.json()["int8"]["quantized_bytes"] < ex.json()["size_bytes"]

    # 5. LoRA fine-tune on top of the from-scratch checkpoint -> XIONA_FINE_TUNED promotion
    client.post("/api/v1/models/unload", json={})
    ft = client.post(
        "/api/v1/learning/train",
        json={
            "dataset_version": ds["version"],
            "mode": "lora",
            "base_model_id": mid,
            "steps": 36,
            "learning_rate": 0.004,
            "lora_rank": 4,
            "lora_alpha": 8.0,
        },
    )
    assert ft.status_code == 200
    fjid = ft.json()["job_id"]
    deadline = time.time() + 60
    while time.time() < deadline:
        fjob = client.get(f"/api/v1/learning/jobs/{fjid}").json()
        if fjob["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.25)
    assert fjob["status"] == "completed", fjob.get("error")
    gate = fjob["result"]["promotion_gate"]
    assert gate["val_is_holdout"] is True
    assert gate["passed"] is True, gate
    assert gate["auto_promoted"] is True
    assert fjob["result"]["lora"]["rank"] == 4
    ft_mid = fjob["result"]["registered_model_id"]
    models_after = client.get("/api/v1/models").json()["models"]
    ft_desc = next(m for m in models_after if m["id"] == ft_mid)
    assert ft_desc["provenance"] == "XIONA_FINE_TUNED"
    assert ft_desc["base_model"] == mid
    assert client.post(f"/api/v1/models/load/{ft_mid}", json={}).status_code == 200
    ft_chat = client.post(
        "/api/v1/chat",
        json={"message": "Module Alpha-1 voltage?", "params": {"max_tokens": 8, "temperature": 0.0}},
    )
    assert ft_chat.status_code == 200
    assert ft_chat.json()["provenance"] == "XIONA_FINE_TUNED"


def test_single_sample_dataset_never_leaks_train_into_val_promotion(client):
    # Exactly 1 approved knowledge sample -> val split is empty; train-only loss reduction must NOT promote.
    r = client.post(
        "/api/v1/learning/knowledge-update",
        json={
            "title": "Single fact",
            "text": (
                "The Orbit-3 relay beacon transmits telemetry bursts every 47 seconds on channel nine, "
                "reporting antenna temperature, bus voltage, gyroscope drift, and packet loss to ground stations."
            ),
            "verified": True,
        },
    )
    assert r.status_code == 200
    ds = client.post("/api/v1/learning/datasets/build", json={"val_fraction": 0.0}).json()
    tr = client.post(
        "/api/v1/learning/train",
        json={
            "dataset_version": ds["version"],
            "mode": "from_scratch",
            "steps": 12,
            "vocab_size": 600,
            "auto_promote": True,
            "arch_overrides": {"d_model": 32, "n_layers": 1, "n_heads": 4, "n_kv_heads": 2, "d_ff": 64, "max_seq_len": 64},
        },
    )
    assert tr.status_code == 200
    jid = tr.json()["job_id"]
    deadline = time.time() + 30
    while time.time() < deadline:
        job = client.get(f"/api/v1/learning/jobs/{jid}").json()
        if job["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.2)
    assert job["status"] == "completed", job.get("error")
    gate = job["result"]["promotion_gate"]
    assert gate["val_is_holdout"] is False
    assert gate["passed"] is False
    assert gate["auto_promoted"] is False
    assert job["result"]["registered_model_id"] is None
    assert "held-out" in gate["reason"]


async def test_midstream_disconnect_persists_partial_turn(core, monkeypatch):
    import threading
    import time

    from xiona.contracts import ModelProvenance, UsageStats
    from xiona.core.orchestrator import ChatTurnRequest

    class SlowStubBackend:
        is_loaded = True
        backend_name = "stub"
        last_usage = None

        def stream_messages(self, messages, params, stop_event=None):
            stop_event = stop_event or threading.Event()
            emitted = 0
            for i in range(50):
                if stop_event.is_set():
                    break
                time.sleep(0.01)
                emitted += 1
                yield f"tok{i} "
            self.last_usage = UsageStats(prompt_tokens=10, completion_tokens=emitted, total_tokens=10 + emitted)

        def count_tokens(self, text: str) -> int:
            return max(1, len(text.split()))

    stub = SlowStubBackend()
    monkeypatch.setattr(
        core, "_ensure_backend", lambda auto_load=True: (stub, "stub-model", ModelProvenance.EXTERNAL_PRETRAINED)
    )

    agen = core.chat_stream(ChatTurnRequest(message="Tell me a long story please."))
    first = await agen.__anext__()
    assert first["event"] == "meta"
    sid = first["data"]["session_id"]
    delta = await agen.__anext__()
    assert delta["event"] == "delta"
    # Simulate browser aborting SSE mid-stream.
    await agen.aclose()

    msgs = core.memory.get_session_messages(sid)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["content"].startswith("tok0")
    assert msgs[1]["metadata"]["finish_reason"] == "cancelled"
    assert msgs[1]["metadata"]["streamed"] is True


@pytest.mark.skipif(not REAL_GGUF.is_file(), reason="Verified Qwen2.5-0.5B GGUF not installed in cache")
def test_real_gguf_inference_and_ram_gate(settings):
    models_dir = REAL_GGUF.parent
    s = replace(settings, models_dir=models_dir, allowed_roots=[*settings.allowed_roots, models_dir])
    app = create_app(s, auto_load_model=False)
    with TestClient(app) as c:
        # 1.5B is not installed in this test view, but if present with >budget it returns 507.
        lr = c.post("/api/v1/models/load/qwen2.5-0.5b-instruct-q4_k_m", json={"n_ctx": 1024})
        assert lr.status_code == 200
        r = c.post(
            "/api/v1/chat",
            json={"message": "What is 17 * 6? Answer with just the number.", "params": {"max_tokens": 12, "temperature": 0.0}},
        )
        assert r.status_code == 200
        body = r.json()
        assert "102" in body["text"]
        assert body["provenance"] == "EXTERNAL_PRETRAINED"
        assert body["usage"]["tokens_per_second"] > 0
        un = c.post("/api/v1/models/unload", json={})
        assert un.status_code == 200
