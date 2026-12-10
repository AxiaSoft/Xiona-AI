"""Registry for the XIONA-owned model family (metadata only; no weights are loaded)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


_REPO_REGISTRY_PATH = Path(__file__).resolve().parents[2] / "configs" / "model_families.json"
_PACKAGE_REGISTRY_PATH = Path(__file__).with_name("model_families.json")
MODEL_FAMILIES_PATH = (
    _REPO_REGISTRY_PATH if _REPO_REGISTRY_PATH.is_file() else _PACKAGE_REGISTRY_PATH
)


def load_model_families(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the family registry without importing any ML framework."""
    source = Path(os.environ.get("XIONA_MODEL_FAMILIES", path or MODEL_FAMILIES_PATH))
    try:
        data = json.loads(source.read_text("utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Model family registry not found: {source}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid model family registry JSON: {source}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("Model family registry must be a JSON object")
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported model family registry schema_version; expected 1")
    policy = data.get("independence_policy")
    if not isinstance(policy, dict):
        raise ValueError("Registry must declare independence_policy")
    if policy.get("external_pretrained_weights_allowed") is not False:
        raise ValueError("External pretrained weights must remain disabled")
    if policy.get("external_model_outputs_allowed") is not False:
        raise ValueError("External model-generated training data must remain disabled")
    if policy.get("initialization") != "random":
        raise ValueError("All family models must initialize from random weights")
    if policy.get("weight_transfer_between_families_allowed") is not False:
        raise ValueError("Cross-family weight transfer must remain disabled")

    families = data.get("families")
    if not isinstance(families, list) or not families:
        raise ValueError("Registry families must be a non-empty list")
    ids: set[str] = set()
    for family in families:
        if not isinstance(family, dict):
            raise ValueError("Each family entry must be an object")
        family_id = family.get("id")
        if not isinstance(family_id, str) or not family_id.isascii() or not family_id.islower():
            raise ValueError(f"Invalid family id: {family_id!r}")
        if family_id in ids:
            raise ValueError(f"Duplicate family id: {family_id}")
        ids.add(family_id)
        for key in ("display_name", "task", "modality", "status"):
            if not isinstance(family.get(key), str) or not family[key].strip():
                raise ValueError(f"Family {family_id!r} needs a non-empty {key}")
        if family.get("from_scratch_training_supported") is True:
            if family.get("modality") != "text":
                raise ValueError(
                    f"Only text-family pilots can currently be enabled: {family_id!r}"
                )
            if family.get("implementation") != "XionaTransformer":
                raise ValueError(
                    f"Text pilot {family_id!r} must use XionaTransformer"
                )
            if not isinstance(family.get("pilot_architecture"), dict):
                raise ValueError(f"Trainable pilot {family_id!r} needs pilot_architecture")
    return data


def get_model_family(family_id: str, path: Path | None = None) -> dict[str, Any]:
    """Return one family by stable id, or raise a helpful KeyError."""
    registry = load_model_families(path)
    for family in registry["families"]:
        if family["id"] == family_id:
            return family
    choices = ", ".join(item["id"] for item in registry["families"])
    raise KeyError(f"Unknown model family {family_id!r}; choose one of: {choices}")
