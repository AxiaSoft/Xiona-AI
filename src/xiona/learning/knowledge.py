"""Verified local document ingestion: TXT/MD/HTML/CSV/JSON/PDF -> chunked semantic memory."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from xiona.contracts import MemoryKind, MemoryStatus
from xiona.memory import LongTermMemoryEngine
from xiona.memory.db import new_id
from xiona.multilingual import MultilingualProcessingEngine
from xiona.security import PathGuard


class _TextHTMLExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr", "section", "article"):
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag in ("p", "div", "li", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self.parts.append(data)


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".txt", ".md", ".markdown", ".rst", ".log"):
        return path.read_text(encoding="utf-8", errors="replace")
    if ext in (".html", ".htm"):
        parser = _TextHTMLExtractor()
        parser.feed(path.read_text(encoding="utf-8", errors="replace"))
        return "".join(parser.parts)
    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return json.dumps(data, ensure_ascii=False, indent=2)
    if ext == ".csv":
        text = path.read_text(encoding="utf-8", errors="replace")
        rows = list(csv.reader(io.StringIO(text)))
        return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows[:5000])
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF ingestion requires 'pypdf' (pip install 'xiona-ai[docs]').") from exc
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise ValueError("Encrypted PDF cannot be read without a password.") from exc
        pages = []
        for i, page in enumerate(reader.pages):
            pages.append(f"--- Page {i + 1} ---\n{page.extract_text() or ''}")
        return "\n\n".join(pages)
    raise ValueError(
        f"Unsupported document extension '{ext}'. Supported: .txt .md .html .json .csv .pdf"
    )


def chunk_text(text: str, target_chars: int = 900, overlap_chars: int = 140) -> list[str]:
    """Paragraph-aware chunking with sentence-boundary snapping (handles Latin, CJK, Arab scripts)."""
    norm = re.sub(r"[ \t]+", " ", text)
    norm = re.sub(r"\n{3,}", "\n\n", norm).strip()
    if not norm:
        return []
    paragraphs = [p.strip() for p in norm.split("\n\n") if p.strip()]
    units: list[str] = []
    for p in paragraphs:
        if len(p) <= target_chars * 1.3:
            units.append(p)
        else:
            sents = re.split(r"(?<=[.!?。！？؟])\s+", p)
            buf = ""
            for s in sents:
                if len(buf) + len(s) + 1 > target_chars and buf:
                    units.append(buf.strip())
                    buf = s
                else:
                    buf = f"{buf} {s}".strip()
            if buf:
                # Hard-wrap pathological single-sentence blocks
                while len(buf) > target_chars * 1.5:
                    units.append(buf[:target_chars].strip())
                    buf = buf[target_chars - overlap_chars :]
                if buf.strip():
                    units.append(buf.strip())

    chunks: list[str] = []
    current = ""
    for u in units:
        if len(current) + len(u) + 2 <= target_chars:
            current = f"{current}\n\n{u}".strip() if current else u
        else:
            if current:
                chunks.append(current)
            tail = current[-overlap_chars:] if overlap_chars > 0 and current else ""
            current = f"{tail}\n\n{u}".strip() if tail else u
    if current:
        chunks.append(current)
    return [c for c in chunks if len(c.strip()) >= 20] or ([norm[:target_chars]] if norm else [])


class DocumentIngestor:
    SUPPORTED_EXTENSIONS = (".txt", ".md", ".markdown", ".rst", ".html", ".htm", ".json", ".csv", ".pdf")

    def __init__(
        self,
        memory: LongTermMemoryEngine,
        multilingual: MultilingualProcessingEngine,
        path_guard: PathGuard,
    ) -> None:
        self.memory = memory
        self.ml = multilingual
        self.guard = path_guard

    def ingest(
        self,
        source_path: str | Path,
        verified: bool = False,
        title: str | None = None,
        text_override: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if text_override is None:
            resolved = self.guard.resolve(source_path, must_exist=True)
            if not resolved.is_file():
                raise ValueError(f"Not a file: {resolved}")
            if resolved.stat().st_size > 64 * 1024 * 1024:
                raise ValueError("Document exceeds 64 MB limit.")
            raw_bytes = resolved.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            text = extract_text(resolved)
            doc_title = title or resolved.name
            src_str = str(resolved)
        else:
            sha = hashlib.sha256(text_override.encode("utf-8")).hexdigest()
            text = text_override
            doc_title = title or "inline_document"
            src_str = f"inline:{doc_title}"

        with self.memory.db.read() as conn:
            existing = conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha,)).fetchone()
        if existing is not None:
            if verified and not existing["verified"]:
                self._set_document_verified(existing["id"], True)
            return {
                "document_id": existing["id"],
                "deduplicated": True,
                "sha256": sha,
                "chunk_count": existing["chunk_count"],
                "verified": bool(verified or existing["verified"]),
            }

        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("Document contains no extractable text (scanned PDFs require OCR — not yet enabled).")
        det = self.ml.detect(text[:2000])
        lang = det.language if det.language != "und" else None
        doc_id = new_id()
        status = MemoryStatus.APPROVED if verified else MemoryStatus.PENDING
        memory_ids: list[str] = []
        with self.memory.db.connect() as conn:
            conn.execute(
                "INSERT INTO documents (id, source_path, title, sha256, verified, language, "
                "chunk_count, created_at, metadata_json) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    doc_id, src_str, doc_title, sha, 1 if verified else 0, lang,
                    len(chunks), time.time(), json.dumps({"char_count": len(text)}),
                ),
            )
        for idx, chunk in enumerate(chunks):
            mid = self.memory.remember(
                content=chunk,
                kind=MemoryKind.SEMANTIC,
                status=status,
                language=lang,
                metadata={
                    "document_id": doc_id,
                    "document_title": doc_title,
                    "chunk_index": idx,
                    "document_sha256": sha,
                },
            )
            memory_ids.append(mid)
        self.memory.audit.record(
            "knowledge.document_ingested",
            details={"document_id": doc_id, "title": doc_title, "chunks": len(chunks), "verified": verified},
        )
        return {
            "document_id": doc_id,
            "deduplicated": False,
            "title": doc_title,
            "sha256": sha,
            "language": lang,
            "chunk_count": len(chunks),
            "memory_ids": memory_ids,
            "verified": verified,
            "status": status.value,
            "seconds": round(time.perf_counter() - t0, 3),
        }

    def _set_document_verified(self, document_id: str, verified: bool) -> int:
        with self.memory.db.read() as conn:
            rows = conn.execute(
                "SELECT id, metadata_json FROM memories WHERE kind = 'semantic'"
            ).fetchall()
        ids = [
            r["id"] for r in rows
            if json.loads(r["metadata_json"] or "{}").get("document_id") == document_id
        ]
        with self.memory.db.connect() as conn:
            conn.execute(
                "UPDATE documents SET verified = ? WHERE id = ?", (1 if verified else 0, document_id)
            )
        for mid in ids:
            self.memory.set_status(mid, MemoryStatus.APPROVED if verified else MemoryStatus.PENDING)
        return len(ids)

    def verify_document(self, document_id: str, verified: bool = True) -> dict[str, Any]:
        with self.memory.db.connect() as conn:
            row = conn.execute("SELECT id FROM documents WHERE id = ?", (document_id,)).fetchone()
            if row is None:
                raise KeyError(f"Document '{document_id}' not found")
        updated = self._set_document_verified(document_id, verified)
        self.memory.audit.record(
            "knowledge.document_verification", details={"document_id": document_id, "verified": verified}
        )
        return {"document_id": document_id, "verified": verified, "chunks_updated": updated}

    def list_documents(self) -> list[dict[str, Any]]:
        with self.memory.db.read() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        return [
            {**{k: r[k] for k in r.keys() if k != "metadata_json"},
             "verified": bool(r["verified"]), "metadata": json.loads(r["metadata_json"] or "{}")}
            for r in rows
        ]

    def delete_document(self, document_id: str) -> int:
        docs = self.list_documents()
        if not any(d["id"] == document_id for d in docs):
            raise KeyError(f"Document '{document_id}' not found")
        with self.memory.db.read() as conn:
            rows = conn.execute("SELECT id, metadata_json FROM memories WHERE kind = 'semantic'").fetchall()
        ids = [
            r["id"] for r in rows
            if json.loads(r["metadata_json"] or "{}").get("document_id") == document_id
        ]
        for mid in ids:
            self.memory.forget(mid)
        with self.memory.db.connect() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        self.memory.audit.record("knowledge.document_deleted", details={"document_id": document_id, "chunks": len(ids)})
        return len(ids)
