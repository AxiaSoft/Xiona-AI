"""Rights-reviewed corpus manifest validation for from-scratch model training.

This module checks declared provenance and local file integrity. It does not provide legal
advice or independently establish that a data license grants model-training rights.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from xiona.model_families import get_model_family

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LANGUAGE_RE = re.compile(r"^[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*$")
_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ALLOWED_SPLITS = {"train", "validation", "test"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_corpus_manifest(manifest_path: Path) -> dict[str, Any]:
    """Validate a local, explicit train/validation manifest and every referenced SHA-256.

    Each entry requires a reviewed license/rights declaration, source, language, split, and
    a content hash. Paths are confined to `corpus_root` and hashes may appear only once,
    preventing a duplicate document from crossing the held-out split.
    """
    manifest_path = Path(manifest_path).expanduser().resolve(strict=True)
    if not manifest_path.is_file():
        raise ValueError(f"Corpus manifest is not a file: {manifest_path}")
    raw = manifest_path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corpus manifest must be valid UTF-8 JSON: {exc}") from exc

    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Corpus manifest schema_version must be 1")
    dataset_id = data.get("dataset_id")
    if not isinstance(dataset_id, str) or not _DATASET_ID_RE.fullmatch(dataset_id):
        raise ValueError(
            "dataset_id must be 1-80 safe ASCII letters, digits, dots, underscores or hyphens"
        )
    family_id = data.get("family_id")
    if not isinstance(family_id, str):
        raise ValueError("family_id is required")
    family = get_model_family(family_id)
    if family.get("from_scratch_training_supported") is not True:
        raise ValueError(
            f"Training is not enabled for {family_id!r}; status={family.get('status')!r}"
        )
    if data.get("training_mode") != "from_scratch":
        raise ValueError(
            "Only training_mode='from_scratch' is accepted for the independent model family"
        )
    if "base_model" not in data or data.get("base_model") not in (None, ""):
        raise ValueError(
            "base_model must be explicitly null; external or existing checkpoints are forbidden"
        )
    if "base_checkpoint" in data and data.get("base_checkpoint") not in (None, ""):
        raise ValueError("External or existing base checkpoints are forbidden for family training")
    if data.get("external_model_outputs") is not False:
        raise ValueError(
            "external_model_outputs must be explicitly false; "
            "model-generated training data is forbidden"
        )

    corpus_root_value = data.get("corpus_root", ".")
    if not isinstance(corpus_root_value, str) or not corpus_root_value:
        raise ValueError("corpus_root must be a non-empty relative path")
    root_candidate = Path(corpus_root_value)
    if root_candidate.is_absolute():
        raise ValueError("corpus_root must be relative to the manifest directory")
    base_dir = manifest_path.parent.resolve()
    corpus_root = (base_dir / root_candidate).resolve(strict=True)
    if not corpus_root.is_dir() or not corpus_root.is_relative_to(base_dir):
        raise ValueError("corpus_root must resolve to a directory inside the manifest directory")

    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("entries must be a non-empty list")

    seen_ids: set[str] = set()
    seen_digests: dict[str, str] = {}
    split_counts = {split: 0 for split in sorted(_ALLOWED_SPLITS)}
    language_counts: dict[str, int] = {}
    total_bytes = 0
    normalized_entries: list[dict[str, Any]] = []

    for index, entry in enumerate(entries):
        label = f"entries[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{label} must be an object")
        entry_id = entry.get("id")
        if not isinstance(entry_id, str) or not _DATASET_ID_RE.fullmatch(entry_id):
            raise ValueError(f"{label}.id is missing or invalid")
        if entry_id in seen_ids:
            raise ValueError(f"Duplicate corpus entry id: {entry_id}")
        seen_ids.add(entry_id)

        rel = entry.get("path")
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
            raise ValueError(f"{label}.path must be a non-empty relative file path")
        file_path = (corpus_root / rel).resolve(strict=True)
        if not file_path.is_file() or not file_path.is_relative_to(corpus_root):
            raise ValueError(f"{label}.path must resolve to a file inside corpus_root")

        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
            raise ValueError(f"{label}.sha256 must be a lowercase SHA-256 hex digest")
        actual_sha = _sha256_file(file_path)
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch for corpus entry {entry_id!r}")
        if actual_sha in seen_digests:
            raise ValueError(
                f"Duplicate corpus content in {entry_id!r} and {seen_digests[actual_sha]!r}; "
                "deduplicate before splitting"
            )
        seen_digests[actual_sha] = entry_id

        language = entry.get("language")
        if not isinstance(language, str) or not _LANGUAGE_RE.fullmatch(language):
            raise ValueError(f"{label}.language must be a BCP-47-style language tag")
        split = entry.get("split")
        if not isinstance(split, str) or split not in _ALLOWED_SPLITS:
            raise ValueError(f"{label}.split must be one of {sorted(_ALLOWED_SPLITS)}")

        license_id = entry.get("license_id")
        evidence = entry.get("rights_evidence")
        source = entry.get("source")
        if (
            not isinstance(license_id, str)
            or not license_id.strip()
            or license_id.strip().lower() in {"unknown", "all", "any"}
        ):
            raise ValueError(
                f"{label}.license_id must identify the reviewed license or rights basis"
            )
        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError(
                f"{label}.rights_evidence is required (license text, permission record, "
                "or review reference)"
            )
        if entry.get("rights_review_status") != "approved":
            raise ValueError(f"{label}.rights_review_status must be 'approved' before training")
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"{label}.source is required for provenance")

        split_counts[split] += 1
        language_counts[language] = language_counts.get(language, 0) + 1
        total_bytes += file_path.stat().st_size
        normalized_entries.append({**entry, "resolved_path": str(file_path)})

    if split_counts["train"] == 0 or split_counts["validation"] == 0:
        raise ValueError(
            "At least one reviewed train entry and one held-out validation entry are required"
        )

    return {
        "dataset_id": dataset_id,
        "family_id": family_id,
        "training_mode": "from_scratch",
        "base_model": None,
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(raw).hexdigest(),
        "corpus_root": str(corpus_root),
        "entries": normalized_entries,
        "entry_count": len(normalized_entries),
        "total_bytes": total_bytes,
        "split_counts": split_counts,
        "language_entry_counts": dict(sorted(language_counts.items())),
        "rights_declarations_checked": True,
        "rights_legality_verified": False,
        "notice": (
            "Declared source/rights fields and file hashes were checked; "
            "legal permission still requires human review."
        ),
    }


def load_text_splits(
    manifest_path: Path,
    *,
    max_total_bytes: int = 4 * 1024 * 1024,
) -> tuple[list[str], list[str], dict[str, Any]]:
    """Load a bounded pilot corpus of UTF-8 .txt/.md files after full manifest validation."""
    report = validate_corpus_manifest(manifest_path)
    if report["total_bytes"] > max_total_bytes:
        raise ValueError(
            f"Pilot corpus is {report['total_bytes']} bytes; limit is {max_total_bytes}. "
            "Large-scale pretraining needs a streaming/sharded trainer, not this in-memory pilot."
        )
    train_texts: list[str] = []
    validation_texts: list[str] = []
    family_id = report["family_id"]
    allowed_suffixes = (
        {".txt", ".md"}
        if family_id == "xio"
        else {
            ".txt", ".md", ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx",
            ".java", ".kt", ".go", ".rs", ".c", ".h", ".cc", ".cpp",
            ".hpp", ".cs", ".rb", ".php", ".sh", ".sql", ".html", ".css",
        }
        if family_id == "xode"
        else set()
    )
    for entry in report["entries"]:
        path = Path(entry["resolved_path"])
        if path.suffix.lower() not in allowed_suffixes:
            raise ValueError(
                f"{family_id} pilot does not accept {path.suffix.lower()!r} files: {entry['path']}"
            )
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"Corpus file changed after validation: {entry['path']}")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Corpus file is not valid UTF-8: {entry['path']}") from exc
        if not text.strip():
            raise ValueError(f"Corpus file is empty: {entry['path']}")
        if entry["split"] == "train":
            train_texts.append(text)
        elif entry["split"] == "validation":
            validation_texts.append(text)
    return train_texts, validation_texts, report
