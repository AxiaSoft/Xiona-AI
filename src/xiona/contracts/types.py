"""Shared, strongly-typed data contracts passed between XIONA components."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class ProfileName(str, Enum):
    LOW_END = "low_end"
    STANDARD = "standard"
    HIGH_PERFORMANCE = "high_performance"


class ModelProvenance(str, Enum):
    """Strict distinction between external weights, fine-tunes, and XIONA-native models."""
    EXTERNAL_PRETRAINED = "EXTERNAL_PRETRAINED"
    FINE_TUNED_EXTERNAL = "FINE_TUNED_EXTERNAL"
    XIONA_FINE_TUNED = "XIONA_FINE_TUNED"
    XIONA_FROM_SCRATCH = "XIONA_FROM_SCRATCH"


class MemoryKind(str, Enum):
    EPISODIC = "episodic"          # past conversation events
    SEMANTIC = "semantic"          # verified facts / knowledge from documents
    PERSONAL = "personal"          # user-approved personal facts/preferences
    SUMMARY = "summary"            # compacted session summaries


class MemoryStatus(str, Enum):
    PENDING = "pending"            # candidate awaiting user approval (personal) or verification (semantic)
    APPROVED = "approved"
    REJECTED = "rejected"


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Role
    content: str
    name: str | None = None
    language: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class GenerationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_tokens: int = Field(default=256, ge=1, le=32768)
    temperature: float = Field(default=0.7, ge=0.0, le=3.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)
    top_k: int = Field(default=40, ge=0, le=1000)
    repeat_penalty: float = Field(default=1.1, ge=0.5, le=2.0)
    stop: list[str] = Field(default_factory=list)
    seed: int | None = None


class UsageStats(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_seconds: float = 0.0
    generation_seconds: float = 0.0
    time_to_first_token_seconds: float = 0.0
    prefill_tokens_per_second: float = 0.0
    tokens_per_second: float = 0.0


class GenerationResult(BaseModel):
    text: str
    model_id: str
    finish_reason: Literal["stop", "length", "cancelled", "error"] = "stop"
    usage: UsageStats = Field(default_factory=UsageStats)
    reasoning_trace: list[str] = Field(default_factory=list)


class RetrievedMemory(BaseModel):
    id: str
    kind: MemoryKind
    content: str
    score: float
    language: str | None = None
    session_id: str | None = None
    created_at: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class CapabilityStatus(BaseModel):
    """Honest capability advertisement: never claim availability without backing implementation."""
    name: str
    available: bool
    backend: str | None = None
    detail: str = ""
    requires_download: bool = False
    install_hint: str | None = None


class HealthReport(BaseModel):
    component: str
    status: Literal["ok", "degraded", "unavailable", "stopped"]
    details: dict[str, Any] = Field(default_factory=dict)
