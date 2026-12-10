from __future__ import annotations

from pathlib import Path

import pytest

from xiona.contracts import Role
from xiona.core.orchestrator import XionaCore
from xiona.learning.knowledge import chunk_text, extract_text
from xiona.security import PathGuard


def test_dataset_refuses_unapproved_data(core):
    sid = core.memory.create_session()
    core.memory.append_message(sid, Role.USER, "Unapproved question")
    core.memory.append_message(sid, Role.ASSISTANT, "Unapproved answer")
    with pytest.raises(ValueError, match="No approved learning samples"):
        core.learning.datasets.build()


def test_dataset_versioning_pii_redaction_and_idempotency(core):
    sid = core.memory.create_session()
    uid = core.memory.append_message(
        sid, Role.USER, "Email me at bob@example.com about XIONA.", approved_for_learning=True
    )
    aid = core.memory.append_message(
        sid, Role.ASSISTANT, "I will remember to contact bob@example.com.", approved_for_learning=True
    )
    ds1 = core.learning.datasets.build()
    assert ds1["sample_count"] == 1
    train_text, val_text = core.learning.datasets.load_split(ds1["version"])
    all_text = "\n".join(train_text + val_text)
    assert "bob@example.com" not in all_text
    assert "[REDACTED_EMAIL]" in all_text
    assert ds1["pii_redactions"]["EMAIL"] == 2

    ds2 = core.learning.datasets.build()
    assert ds2["deduplicated"] is True
    assert ds2["version"] == ds1["version"]

    # Revoking approval removes it from future dataset content -> new hash or empty error.
    core.memory.set_learning_approval([uid, aid], False)
    with pytest.raises(ValueError):
        core.learning.datasets.build()


def test_feedback_creates_sft_and_dpo_pairs(core):
    sid = core.memory.create_session()
    core.memory.append_message(sid, Role.USER, "What is 2+2?")
    aid = core.memory.append_message(sid, Role.ASSISTANT, "5")
    core.learning.feedback.submit(aid, rating=-1, correction="4", approve_for_learning=True)
    ds = core.learning.datasets.build()
    assert ds["dpo_count"] == 1
    dpo_file = Path(ds["path"]).parent / "dpo.jsonl"
    content = dpo_file.read_text("utf-8")
    assert '"chosen": "4"' in content
    assert '"rejected": "5"' in content


def test_document_ingestion_verification_and_deletion(core, tmp_path: Path):
    doc = tmp_path / "spec.md"
    doc.write_text(
        "# Falcon Drone\n\n"
        "The Falcon X2 drone has a maximum flight range of 84 kilometers on a single charge. "
        "It weighs 1.9 kilograms and uses redundant GPS receivers.\n\n" * 3,
        encoding="utf-8",
    )
    # Unverified -> pending semantic chunks, invisible to retrieve()
    ing = core.learning.documents.ingest(doc, verified=False)
    assert ing["chunk_count"] >= 1
    assert core.memory.retrieve("Falcon X2 flight range kilometers", k=3) == []

    core.learning.documents.verify_document(ing["document_id"], True)
    hits = core.memory.retrieve("Falcon X2 flight range kilometers", k=3)
    assert hits and "84 kilometers" in hits[0].content

    # Re-ingest unchanged bytes -> deduplicated
    again = core.learning.documents.ingest(doc, verified=True)
    assert again["deduplicated"] is True

    deleted = core.learning.documents.delete_document(ing["document_id"])
    assert deleted == ing["chunk_count"]
    assert core.memory.retrieve("Falcon X2 flight range kilometers", k=3) == []


def test_html_csv_extraction_and_chunking(tmp_path: Path):
    html = tmp_path / "page.html"
    html.write_text("<html><script>evil()</script><body><h1>Title</h1><p>Visible paragraph text.</p></body></html>")
    txt = extract_text(html)
    assert "Visible paragraph text." in txt
    assert "evil()" not in txt
    chunks = chunk_text("Sentence one about transformers. " * 120, target_chars=400, overlap_chars=40)
    assert len(chunks) >= 4
    assert all(len(c) <= 700 for c in chunks)


def test_knowledge_update_without_retraining_verified(core):
    res = core.learning.knowledge_update_without_retraining(
        text="The Zephyr-9 sensor operates at 915 MHz with a sleep current of 2 microamps.",
        title="Zephyr-9 datasheet",
        verified=True,
        test_query="What frequency does the Zephyr-9 sensor use?",
    )
    assert res["new_knowledge_retrieved_at_rank1"] is True
    assert "915 MHz" in res["top_results_after"][0]["content"]
