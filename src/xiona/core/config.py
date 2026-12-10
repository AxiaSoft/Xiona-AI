"""Environment-driven configuration with safe local defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (never overrides already-exported environment variables)."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "configs" / "profiles.yaml").is_file():
            return parent
    return Path.cwd()


def _expand(p: str, base: Path) -> Path:
    path = Path(os.path.expanduser(p))
    return path if path.is_absolute() else (base / path).resolve()


@dataclass(slots=True)
class XionaSettings:
    project_root: Path
    data_dir: Path
    models_dir: Path
    configs_dir: Path
    allowed_roots: list[Path] = field(default_factory=list)
    host: str = "0.0.0.0"
    port: int = 8420
    network_mode: str = "strict"  # "strict" (offline) | "allow_updates"
    profile_override: str = "auto"
    encrypt_personal_memory: bool = True
    redact_pii_in_datasets: bool = True
    api_token: str | None = None
    embedder_backend: str = "auto"  # "auto" | "sentence_transformers" | "tfidf"
    short_term_turns: int = 12

    @property
    def db_path(self) -> Path:
        return self.data_dir / "xiona.db"

    @property
    def vector_dir(self) -> Path:
        return self.data_dir / "vectors"

    @property
    def key_path(self) -> Path:
        return self.data_dir / ".xiona_personal.key"

    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @property
    def checkpoints_dir(self) -> Path:
        return self.data_dir / "checkpoints"

    @property
    def artifacts_dir(self) -> Path:
        return self.data_dir / "artifacts"

    @classmethod
    def from_env(cls, base_dir: Path | None = None) -> "XionaSettings":
        root = (base_dir or _find_project_root()).resolve()
        _load_dotenv(root / ".env")
        env = os.environ
        data_dir = _expand(env.get("XIONA_DATA_DIR", "./data"), root)
        models_dir = _expand(
            env.get("XIONA_MODELS_DIR", str(Path.home() / ".cache" / "xiona" / "models")), root
        )
        data_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(data_dir, 0o700)
        except OSError:
            pass
        models_dir.mkdir(parents=True, exist_ok=True)

        default_roots = [data_dir, models_dir, root / "configs", root / "tests"]
        raw_roots = env.get("XIONA_ALLOWED_ROOTS", "")
        allowed = [_expand(p, root) for p in raw_roots.split(",") if p.strip()] or default_roots

        token = env.get("XIONA_API_TOKEN") or None
        return cls(
            project_root=root,
            data_dir=data_dir,
            models_dir=models_dir,
            configs_dir=root / "configs",
            allowed_roots=allowed,
            host=env.get("XIONA_HOST", "0.0.0.0"),
            port=int(env.get("XIONA_PORT", "8420")),
            network_mode=env.get("XIONA_NETWORK_MODE", "strict"),
            profile_override=env.get("XIONA_PROFILE", "auto").lower(),
            encrypt_personal_memory=env.get("XIONA_ENCRYPT_PERSONAL_MEMORY", "true").lower()
            in ("1", "true", "yes"),
            redact_pii_in_datasets=env.get("XIONA_REDACT_PII_IN_DATASETS", "true").lower()
            in ("1", "true", "yes"),
            api_token=token,
            embedder_backend=env.get("XIONA_EMBEDDER", "auto").lower(),
            short_term_turns=int(env.get("XIONA_SHORT_TERM_TURNS", "12")),
        )
