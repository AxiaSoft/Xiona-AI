"""API request/response schemas (strict validation at the HTTP boundary)."""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field

from xiona.contracts import GenerationParams, MemoryKind, MemoryStatus


class ChatRequestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=100_000)
    session_id: str | None = None
    request_id: str | None = None
    language: str = "auto"
    params: GenerationParams = Field(default_factory=GenerationParams)
    use_memory: bool = True
    memory_kinds: list[MemoryKind] | None = None
    memory_top_k: int = Field(default=5, ge=0, le=20)
    approved_for_learning: bool = False
    auto_load_model: bool = True
    system_override: str | None = None


class CancelRequest(BaseModel):
    request_id: str | None = None
    session_id: str | None = None


class ProfileOverrideBody(BaseModel):
    profile: Literal["auto", "low_end", "standard", "high_performance"] = "auto"


class DetectLanguageBody(BaseModel):
    text: str = Field(min_length=1, max_length=50_000)


class TranslateBody(BaseModel):
    text: str = Field(min_length=1, max_length=10_000)
    source_lang: str
    target_lang: str


class MemoryCreateBody(BaseModel):
    content: str = Field(min_length=1, max_length=64_000)
    kind: MemoryKind = MemoryKind.PERSONAL
    status: MemoryStatus | None = None
    session_id: str | None = None
    language: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryUpdateBody(BaseModel):
    content: str = Field(min_length=1, max_length=64_000)


class MemoryStatusBody(BaseModel):
    status: MemoryStatus


class MemorySearchBody(BaseModel):
    query: str = Field(min_length=1, max_length=10_000)
    k: int = Field(default=5, ge=1, le=50)
    kinds: list[MemoryKind] | None = None
    session_id: str | None = None


class ModelLoadBody(BaseModel):
    n_ctx: int | None = Field(default=None, ge=128, le=131072)


class ModelDownloadBody(BaseModel):
    catalog_id: str
    confirm_online: bool = False


class ModelRegisterBody(BaseModel):
    path: str
    model_id: str | None = None


class FeedbackBody(BaseModel):
    message_id: str
    rating: int = Field(ge=-1, le=5)
    correction: str | None = None
    reasons: str = ""
    approve_for_learning: bool = False


class ApproveMessagesBody(BaseModel):
    message_ids: list[str] = Field(min_length=1)
    approved: bool = True


class IngestPathBody(BaseModel):
    path: str | None = None
    text: str | None = None
    title: str | None = None
    verified: bool = False


class VerifyDocumentBody(BaseModel):
    verified: bool = True


class DatasetBuildBody(BaseModel):
    include_conversations: bool = True
    include_corrections: bool = True
    include_documents: bool = True
    val_fraction: float = Field(default=0.1, ge=0.0, le=0.5)


class TrainStartBody(BaseModel):
    dataset_version: str | None = None
    mode: Literal["from_scratch", "full_finetune", "lora"] = "from_scratch"
    steps: int = Field(default=200, ge=1, le=100_000)
    vocab_size: int = Field(default=4000, ge=512, le=128_000)
    base_model_id: str | None = None
    learning_rate: float = Field(default=1e-3, gt=0, le=1.0)
    lora_rank: int = Field(default=8, ge=1, le=128)
    lora_alpha: float = Field(default=16.0, gt=0, le=1024.0)
    auto_promote: bool = True
    arch_overrides: dict[str, Any] | None = None


class EvaluateBody(BaseModel):
    include_generation: bool = False


class KnowledgeUpdateBody(BaseModel):
    text: str = Field(min_length=10)
    title: str = Field(min_length=1)
    verified: bool = True
    test_query: str | None = None


class ExportOnnxBody(BaseModel):
    model_id: str
    quantize_int8: bool = True


class ImageGenBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: str = ""
    width: int = Field(default=512, ge=64, le=2048)
    height: int = Field(default=512, ge=64, le=2048)
    steps: int = Field(default=4, ge=1, le=50)
    guidance_scale: float = Field(default=0.0, ge=0.0, le=30.0)
    seed: int | None = None
    style: str = "none"
    model_dir: str | None = None
    init_image_path: str | None = None
    mask_image_path: str | None = None
    strength: float = Field(default=0.75, gt=0.0, le=1.0)
    allow_low_end_override: bool = False


class TTSBody(BaseModel):
    text: str = Field(min_length=1, max_length=10_000)
    voice: str | None = None
    length_scale: float = Field(default=1.0, gt=0.2, le=4.0)
