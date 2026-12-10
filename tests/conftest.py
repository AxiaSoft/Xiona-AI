from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from xiona.core.config import XionaSettings
from xiona.hardware import HardwareOptimizationEngine
from xiona.memory import LongTermMemoryEngine
from xiona.multilingual import MultilingualProcessingEngine


@pytest.fixture()
def settings(tmp_path: Path) -> XionaSettings:
    base = XionaSettings.from_env(base_dir=Path(__file__).resolve().parents[1])
    data_dir = tmp_path / "data"
    models_dir = tmp_path / "models"
    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    return replace(
        base,
        data_dir=data_dir,
        models_dir=models_dir,
        allowed_roots=[data_dir, models_dir, tmp_path],
        api_token=None,
        embedder_backend="tfidf",
    )


@pytest.fixture()
def memory(settings: XionaSettings) -> LongTermMemoryEngine:
    return LongTermMemoryEngine(settings)


@pytest.fixture()
def ml(settings: XionaSettings) -> MultilingualProcessingEngine:
    return MultilingualProcessingEngine(settings)


@pytest.fixture()
def hardware(settings: XionaSettings) -> HardwareOptimizationEngine:
    return HardwareOptimizationEngine(settings)


@pytest.fixture()
def core(settings: XionaSettings):
    from xiona.core.orchestrator import XionaCore

    c = XionaCore(settings)
    c._started = True
    return c
