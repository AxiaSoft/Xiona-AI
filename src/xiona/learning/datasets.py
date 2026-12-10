"""Immutable, content-addressed training dataset builder with PII redaction & lineage."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

from xiona.memory.db import Database, new_id
from xiona.multilingual import MultilingualProcessingEngine
from xiona.security import AuditLog, PIIRedactor
from xiona.language.templates import format_prompt
from xiona.contracts import ChatMessage, Role


class DatasetBuilder:
    def __init__(
        self,
        db: Database,
        datasets_dir: Path,
        multilingual: MultilingualProcessingEngine,
        audit: AuditLog,
        redact_pii: bool = True,
    ) -> None:
        self.db = db
        self.datasets_dir = datasets_dir
        self.ml = multilingual
        self.audit = audit
        self.redact_pii = redact_pii

    def collect_approved_turns(self) -> list[dict[str, Any]]:
        """Pair approved user messages with their immediate approved assistant reply."""
        with self.db.read() as conn:
            approved = conn.execute(
                "SELECT m1.session_id AS session_id, m1.id AS user_id, m2.id AS assistant_id, "
                "m1.content AS prompt, m2.content AS response, m1.language AS language, m1.created_at AS created_at "
                "FROM messages m1 JOIN messages m2 ON m2.session_id = m1.session_id "
                "WHERE m1.role = 'user' AND m2.role = 'assistant' "
                "AND m1.approved_for_learning = 1 AND m2.approved_for_learning = 1 "
                "AND m2.rowid = (SELECT MIN(m3.rowid) FROM messages m3 WHERE m3.session_id = m1.session_id "
                "  AND m3.role = 'assistant' AND m3.rowid > m1.rowid) "
                "ORDER BY m1.created_at ASC"
            ).fetchall()
        return [dict(r) for r in approved]

    def collect_correction_pairs(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Corrections on assistant messages yield SFT targets + DPO (chosen, rejected) pairs."""
        with self.db.read() as conn:
            rows = conn.execute(
                "SELECT f.id AS feedback_id, f.message_id, f.session_id, f.rating, f.correction, "
                "m.content AS rejected FROM feedback f JOIN messages m ON m.id = f.message_id "
                "WHERE f.correction IS NOT NULL AND TRIM(f.correction) != '' "
                "ORDER BY f.created_at ASC"
            ).fetchall()
        sft: list[dict[str, Any]] = []
        dpo: list[dict[str, Any]] = []
        for r in rows:
            with self.db.read() as conn:
                u = conn.execute(
                    "SELECT content, language FROM messages WHERE session_id = ? AND role = 'user' "
                    "AND rowid < (SELECT rowid FROM messages WHERE id = ?) "
                    "ORDER BY rowid DESC LIMIT 1",
                    (r["session_id"], r["message_id"]),
                ).fetchone()
            if u is None:
                continue
            sft.append({
                "prompt": u["content"], "response": r["correction"], "language": u["language"],
                "source": "user_correction", "source_id": r["feedback_id"],
            })
            dpo.append({
                "prompt": u["content"], "chosen": r["correction"], "rejected": r["rejected"],
                "language": u["language"], "feedback_id": r["feedback_id"],
            })
        return sft, dpo

    def collect_verified_documents(self) -> list[dict[str, Any]]:
        with self.db.read() as conn:
            docs = {r["id"]: dict(r) for r in conn.execute(
                "SELECT id, title, verified FROM documents WHERE verified = 1"
            ).fetchall()}
            mems = conn.execute(
                "SELECT content, language, metadata_json FROM memories "
                "WHERE kind = 'semantic' AND status = 'approved' ORDER BY created_at ASC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for m in mems:
            meta = json.loads(m["metadata_json"] or "{}")
            doc_id = meta.get("document_id")
            if doc_id in docs:
                title = docs[doc_id]["title"]
                out.append({
                    "text": f"Document: {title}\n\n{m['content']}",
                    "language": m["language"],
                    "source": "verified_document",
                    "source_id": doc_id,
                })
        return out

    def build(
        self,
        include_conversations: bool = True,
        include_corrections: bool = True,
        include_documents: bool = True,
        val_fraction: float = 0.1,
        system_prompt: str = "You are XIONA, a helpful, accurate local AI assistant.",
    ) -> dict[str, Any]:
        redactor = PIIRedactor()
        redaction_totals: dict[str, int] = {}
        lang_counts: dict[str, int] = {}

        def clean(text: str) -> str:
            if not self.redact_pii:
                return text
            res = redactor.redact(text)
            for k, v in res.redactions.items():
                redaction_totals[k] = redaction_totals.get(k, 0) + v
            return res.text

        def detect_lang(text: str, hint: str | None) -> str:
            if hint and self.ml.registry.is_valid_code(hint):
                return self.ml.registry.normalize(hint)
            d = self.ml.detect(text)
            return d.language

        sft_records: list[dict[str, Any]] = []
        dpo_records: list[dict[str, Any]] = []
        pretrain_texts: list[str] = []
        seen: set[str] = set()

        if include_conversations:
            for t in self.collect_approved_turns():
                p, r = clean(t["prompt"].strip()), clean(t["response"].strip())
                if not p or not r:
                    continue
                key = hashlib.sha256(f"{p}\x00{r}".encode("utf-8")).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                lang = detect_lang(p, t.get("language"))
                sft_records.append({
                    "prompt": p, "response": r, "language": lang,
                    "source": "approved_conversation", "source_id": t["user_id"], "dedup_key": key,
                })
                pretrain_texts.append(
                    format_prompt(
                        [ChatMessage(role=Role.SYSTEM, content=system_prompt),
                         ChatMessage(role=Role.USER, content=p),
                         ChatMessage(role=Role.ASSISTANT, content=r)],
                        "xiona_chatml",
                    )
                )

        if include_corrections:
            corr_sft, corr_dpo = self.collect_correction_pairs()
            for c in corr_sft:
                p, r = clean(c["prompt"].strip()), clean(c["response"].strip())
                key = hashlib.sha256(f"{p}\x00{r}".encode("utf-8")).hexdigest()
                if key not in seen:
                    seen.add(key)
                    lang = detect_lang(p, c.get("language"))
                    sft_records.append({
                        "prompt": p, "response": r, "language": lang,
                        "source": "user_correction", "source_id": c["source_id"], "dedup_key": key,
                    })
                    pretrain_texts.append(
                        format_prompt(
                            [ChatMessage(role=Role.SYSTEM, content=system_prompt),
                             ChatMessage(role=Role.USER, content=p),
                             ChatMessage(role=Role.ASSISTANT, content=r)],
                            "xiona_chatml",
                        )
                    )
            for d in corr_dpo:
                if d["rejected"].strip() == d["chosen"].strip():
                    continue  # identical chosen/rejected pairs carry zero preference signal
                dpo_records.append({
                    "prompt": clean(d["prompt"]), "chosen": clean(d["chosen"]),
                    "rejected": clean(d["rejected"]), "language": detect_lang(d["prompt"], d.get("language")),
                    "feedback_id": d["feedback_id"],
                })

        if include_documents:
            for doc in self.collect_verified_documents():
                txt = clean(doc["text"])
                key = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                lang = detect_lang(txt, doc.get("language"))
                sft_records.append({
                    "text": txt, "language": lang, "source": "verified_document",
                    "source_id": doc["source_id"], "dedup_key": key,
                })
                pretrain_texts.append(txt)

        if not sft_records:
            raise ValueError(
                "No approved learning samples found. Approve conversation turns, submit corrections, "
                "or ingest verified documents first. XIONA never fabricates training data."
            )

        # Deterministic content-hash ordering for reproducible splits regardless of insertion order.
        sft_records.sort(key=lambda r: r["dedup_key"])
        for r in sft_records:
            lang_counts[r["language"]] = lang_counts.get(r["language"], 0) + 1

        n_val = max(1, int(round(len(sft_records) * val_fraction))) if len(sft_records) >= 5 else (
            1 if len(sft_records) >= 2 else 0
        )
        val_records = sft_records[:n_val]
        train_records = sft_records[n_val:]
        val_keys = {r["dedup_key"] for r in val_records}
        train_texts = [
            format_prompt(
                [ChatMessage(role=Role.SYSTEM, content=system_prompt),
                 ChatMessage(role=Role.USER, content=r["prompt"]),
                 ChatMessage(role=Role.ASSISTANT, content=r["response"])],
                "xiona_chatml",
            ) if "prompt" in r else r["text"]
            for r in train_records
        ]
        val_texts = [
            format_prompt(
                [ChatMessage(role=Role.SYSTEM, content=system_prompt),
                 ChatMessage(role=Role.USER, content=r["prompt"]),
                 ChatMessage(role=Role.ASSISTANT, content=r["response"])],
                "xiona_chatml",
            ) if "prompt" in r else r["text"]
            for r in val_records
        ]

        manifest_core = {
            "format_version": 1,
            "sample_count": len(sft_records),
            "train_count": len(train_records),
            "val_count": len(val_records),
            "dpo_count": len(dpo_records),
            "source_counts": {
                src: sum(1 for r in sft_records if r["source"] == src)
                for src in sorted({r["source"] for r in sft_records})
            },
            "language_distribution": lang_counts,
            "pii_redactions": redaction_totals,
            "record_hashes": [r["dedup_key"] for r in sft_records],
        }
        digest = hashlib.sha256(
            json.dumps(manifest_core, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        version = f"ds-{time.strftime('%Y%m%d')}-{digest[:12]}"

        with self.db.read() as conn:
            existing = conn.execute("SELECT * FROM datasets WHERE sha256 = ?", (digest,)).fetchone()
        if existing is not None:
            return {
                "dataset_id": existing["id"], "version": existing["version"], "sha256": digest,
                "deduplicated": True, "sample_count": existing["sample_count"],
                "train_count": existing["train_count"], "val_count": existing["val_count"],
                "path": existing["manifest_path"],
            }

        out_dir = self.datasets_dir / version
        out_dir.mkdir(parents=True, exist_ok=True)

        def write_jsonl(name: str, rows: list[dict[str, Any]]) -> None:
            with (out_dir / name).open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        train_jsonl = [
            {**{k: v for k, v in r.items() if k != "dedup_key"}, "text": txt}
            for r, txt in zip(train_records, train_texts)
        ]
        val_jsonl = [
            {**{k: v for k, v in r.items() if k != "dedup_key"}, "text": txt}
            for r, txt in zip(val_records, val_texts)
        ]
        write_jsonl("train.jsonl", train_jsonl)
        write_jsonl("val.jsonl", val_jsonl)
        write_jsonl("dpo.jsonl", dpo_records)
        (out_dir / "train.txt").write_text("\n<|eos|>\n".join(train_texts) + "\n", encoding="utf-8")
        (out_dir / "val.txt").write_text(
            ("\n<|eos|>\n".join(val_texts) + "\n") if val_texts else "", encoding="utf-8"
        )

        manifest = {
            **{k: v for k, v in manifest_core.items() if k != "record_hashes"},
            "version": version,
            "sha256": digest,
            "created_at": time.time(),
            "pii_redaction_enabled": self.redact_pii,
            "files": ["train.jsonl", "val.jsonl", "dpo.jsonl", "train.txt", "val.txt"],
        }
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        ds_id = new_id()
        with self.db.connect() as conn:
            conn.execute(
                "INSERT INTO datasets (id, version, created_at, sha256, sample_count, train_count, "
                "val_count, source_summary_json, manifest_path) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    ds_id, version, manifest["created_at"], digest, len(sft_records),
                    len(train_records), len(val_records),
                    json.dumps({"sources": manifest["source_counts"], "languages": lang_counts, "pii": redaction_totals}),
                    str(manifest_path),
                ),
            )
        self.audit.record(
            "learning.dataset_built",
            details={"version": version, "samples": len(sft_records), "pii_redactions": redaction_totals},
        )
        return {
            "dataset_id": ds_id, "version": version, "sha256": digest, "deduplicated": False,
            **{k: v for k, v in manifest.items() if k not in ("version",)},
            "path": str(manifest_path),
        }

    def list_datasets(self) -> list[dict[str, Any]]:
        with self.db.read() as conn:
            rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
        return [
            {**{k: r[k] for k in r.keys() if k != "source_summary_json"},
             "summary": json.loads(r["source_summary_json"] or "{}")}
            for r in rows
        ]

    def load_split(self, version: str) -> tuple[list[str], list[str]]:
        with self.db.read() as conn:
            row = conn.execute("SELECT manifest_path FROM datasets WHERE version = ?", (version,)).fetchone()
        if row is None:
            raise KeyError(f"Dataset version '{version}' not found")
        d = Path(row["manifest_path"]).parent
        def read_split(name: str) -> list[str]:
            p = d / name
            if not p.is_file():
                return []
            return [
                json.loads(line)["text"]
                for line in p.read_text("utf-8").splitlines()
                if line.strip()
            ]
        return read_split("train.jsonl"), read_split("val.jsonl")
