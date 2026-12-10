from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from xiona.corpus_manifest import load_text_splits, validate_corpus_manifest
from xiona.model_families import get_model_family, load_model_families


def _write_manifest(tmp_path: Path, *, validation_text: str = "validation text") -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    train = corpus / "train.txt"
    validation = corpus / "validation.txt"
    train.write_text("A rights-reviewed Xio pilot sample.\nسلام زیونا\n", encoding="utf-8")
    validation.write_text(validation_text, encoding="utf-8")

    def entry(entry_id: str, path: Path, language: str, split: str) -> dict[str, str]:
        return {
            "id": entry_id,
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "language": language,
            "split": split,
            "license_id": "XIONA-OWNED",
            "rights_evidence": "tests own this fixture; not production data",
            "rights_review_status": "approved",
            "source": "unit-test-fixture",
        }

    manifest = {
        "schema_version": 1,
        "dataset_id": "xio-pilot-test",
        "family_id": "xio",
        "training_mode": "from_scratch",
        "base_model": None,
        "external_model_outputs": False,
        "corpus_root": "corpus",
        "entries": [
            entry("train-en-fa", train, "en", "train"),
            entry("validation-en", validation, "en", "validation"),
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return path


def test_model_registry_forbids_external_models_and_names_all_four_families():
    registry = load_model_families()
    assert registry["independence_policy"] == {
        "external_pretrained_weights_allowed": False,
        "external_model_outputs_allowed": False,
        "initialization": "random",
        "weight_transfer_between_families_allowed": False,
    }
    names = {row["id"]: row["display_name"] for row in registry["families"]}
    assert names == {"xio": "Xio", "xode": "Xode", "hoto": "Hoto", "dio": "Dio"}
    assert all("N.N" not in name and "n.n" not in name for name in names.values())
    assert get_model_family("xio")["from_scratch_training_supported"] is True
    assert get_model_family("xode")["from_scratch_training_supported"] is True
    assert get_model_family("dio")["from_scratch_training_supported"] is False


def test_manifest_checks_provenance_hashes_splits_and_text_loading(tmp_path: Path):
    manifest = _write_manifest(tmp_path)
    report = validate_corpus_manifest(manifest)
    assert report["family_id"] == "xio"
    assert report["split_counts"] == {"test": 0, "train": 1, "validation": 1}
    assert report["rights_declarations_checked"] is True
    assert report["rights_legality_verified"] is False
    train, validation, _ = load_text_splits(manifest)
    assert len(train) == len(validation) == 1
    assert "سلام زیونا" in train[0]


def test_xode_pilot_accepts_source_files_but_remains_from_scratch(tmp_path: Path):
    manifest = _write_manifest(tmp_path)
    data = json.loads(manifest.read_text("utf-8"))
    data["family_id"] = "xode"
    data["dataset_id"] = "xode-pilot-test"
    train = tmp_path / "corpus" / "train.py"
    validation = tmp_path / "corpus" / "validation.py"
    (tmp_path / "corpus" / "train.txt").rename(train)
    (tmp_path / "corpus" / "validation.txt").rename(validation)
    train.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    validation.write_text("def square(x):\n    return x * x\n", encoding="utf-8")
    for entry, path in zip(data["entries"], (train, validation)):
        entry["path"] = path.name
        entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(data), encoding="utf-8")

    train_texts, validation_texts, report = load_text_splits(manifest)
    assert report["family_id"] == "xode"
    assert "def add" in train_texts[0]
    assert "def square" in validation_texts[0]


def test_manifest_rejects_missing_rights_review_and_external_base(tmp_path: Path):
    manifest = _write_manifest(tmp_path)
    data = json.loads(manifest.read_text("utf-8"))
    data["entries"][0]["rights_review_status"] = "pending"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="rights_review_status"):
        validate_corpus_manifest(manifest)

    data["entries"][0]["rights_review_status"] = "approved"
    data["base_model"] = "external-checkpoint"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="base_model must be explicitly null"):
        validate_corpus_manifest(manifest)


def test_manifest_rejects_content_tampering_and_cross_split_duplicates(tmp_path: Path):
    manifest = _write_manifest(tmp_path)
    data = json.loads(manifest.read_text("utf-8"))
    (tmp_path / "corpus" / "train.txt").write_text("tampered", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_corpus_manifest(manifest)

    manifest = _write_manifest(tmp_path / "fresh")
    data = json.loads(manifest.read_text("utf-8"))
    data["entries"][1]["sha256"] = data["entries"][0]["sha256"]
    # Copy identical bytes so the hash is authentic but duplicated across the holdout.
    (tmp_path / "fresh" / "corpus" / "validation.txt").write_bytes(
        (tmp_path / "fresh" / "corpus" / "train.txt").read_bytes()
    )
    data["entries"][1]["sha256"] = hashlib.sha256(
        (tmp_path / "fresh" / "corpus" / "validation.txt").read_bytes()
    ).hexdigest()
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate corpus content"):
        validate_corpus_manifest(manifest)


def test_manifest_rejects_unimplemented_family_and_path_escape(tmp_path: Path):
    manifest = _write_manifest(tmp_path)
    data = json.loads(manifest.read_text("utf-8"))
    data["family_id"] = "dio"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="Training is not enabled"):
        validate_corpus_manifest(manifest)

    manifest = _write_manifest(tmp_path / "fresh")
    data = json.loads(manifest.read_text("utf-8"))
    data["entries"][0]["path"] = "../../outside.txt"
    manifest.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises((ValueError, FileNotFoundError)):
        validate_corpus_manifest(manifest)
