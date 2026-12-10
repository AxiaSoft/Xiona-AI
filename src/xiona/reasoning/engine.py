"""Reasoning Engine: query analysis, grounded multi-step planning, and verification policies.

Adapts deliberation depth to the hardware profile:
- Profile A (low_end): 1 pass (direct grounded answer) — saves CPU/RAM.
- Profile B (standard): up to 2 passes (plan + answer).
- Profile C (high_performance): up to 3 passes (plan + answer + verification).
Never fabricates latent chain-of-thought; exposes the actual structured plan applied to the prompt.
"""
from __future__ import annotations

import re
from typing import Any

from xiona.contracts import (
    BaseReasoningEngine,
    CapabilityStatus,
    HealthReport,
    RetrievedMemory,
    XionaComponent,
)

_MATH_LOGIC_RE = re.compile(
    r"(\b\d+\s*[-+*/^]\s*\d+\b|\bprove\b|\bderive\b|\bwhy\b|\bcompare\b|\btrade-?offs?\b|"
    r"\bstep by step\b|\bif\b.*\bthen\b|\bbug\b|\berror\b|```|"
    r"اثبات|چرا|مقایسه|قدم\s*به\s*قدم|لماذا|قارن|warum|vergleiche|pourquoi)",
    re.IGNORECASE | re.DOTALL,
)
_MEMORY_QUERY_RE = re.compile(
    r"(\bremember\b|\blast time\b|\bmy (?:name|preference|favorite|email|goal|project)\b|"
    r"\bearlier\b|\baccording to (?:the )?(?:doc|document|pdf|file)\b|"
    r"یادت|ترجیح\s+من|اسم\s+من|سند|تتذكر|اسمي|مستند)",
    re.IGNORECASE,
)


class ReasoningEngine(XionaComponent, BaseReasoningEngine):
    name = "reasoning"

    def __init__(self) -> None:
        super().__init__()
        self._last_analysis: dict[str, Any] = {}

    def classify(self, query: str, memories: list[RetrievedMemory]) -> dict[str, Any]:
        q = query.strip()
        needs_memory = bool(_MEMORY_QUERY_RE.search(q)) or any(
            m.kind.value in ("personal", "semantic") and m.score > 0.28 for m in memories
        )
        complex_reasoning = bool(_MATH_LOGIC_RE.search(q)) or len(q) > 600
        if needs_memory and complex_reasoning:
            category = "grounded_multi_step"
        elif needs_memory:
            category = "memory_grounded_recall"
        elif complex_reasoning:
            category = "analytical_multi_step"
        elif len(q) < 40 and q.endswith("?") is False and len(q.split()) <= 3:
            category = "conversational"
        else:
            category = "direct_qa"
        analysis = {
            "category": category,
            "needs_memory_grounding": needs_memory,
            "multi_step": complex_reasoning,
            "retrieved_memory_count": len(memories),
        }
        self._last_analysis = analysis
        return analysis

    def plan(self, query: str, context: list[str], max_passes: int = 1) -> list[str]:
        analysis = self.classify(query, [])
        steps: list[str] = []
        cat = analysis["category"]
        if max_passes >= 2 and analysis["multi_step"]:
            steps.append("Decompose the question into sub-problems and identify assumptions.")
        if context:
            steps.append("Check retrieved approved/verified memory entries for directly supporting facts.")
        steps.append("Formulate the answer in the user's language with explicit uncertainty where needed.")
        if max_passes >= 3 and analysis["multi_step"]:
            steps.append("Run a verification pass: check arithmetic/logic consistency and unsupported claims.")
        if cat == "conversational":
            steps = ["Respond naturally and concisely without unnecessary scaffolding."]
        return steps

    def build_directive(self, query: str, memories: list[RetrievedMemory], max_passes: int) -> tuple[str, list[str]]:
        analysis = self.classify(query, memories)
        context_texts = [m.content for m in memories]
        steps = self.plan(query, context_texts, max_passes)
        if analysis["category"] == "conversational":
            return "", steps
        lines = ["Internal response policy for this turn:"]
        if analysis["multi_step"] and max_passes >= 2:
            lines.append(
                "- Think through the problem carefully before writing the final answer; "
                "structure multi-part answers clearly."
            )
        if analysis["needs_memory_grounding"]:
            lines.append(
                "- Prioritize retrieved approved memories for personal/document facts. "
                "If the answer is absent from memory and general knowledge, state that explicitly."
            )
        if max_passes >= 3 and analysis["multi_step"]:
            lines.append("- Double-check calculations and logical consistency before finalizing.")
        return "\n".join(lines), steps

    def capabilities(self) -> list[CapabilityStatus]:
        return [
            CapabilityStatus(
                name="reasoning.adaptive_deliberation",
                available=True,
                backend="profile_gated_planner",
                detail="1 pass (low_end) / 2 passes (standard) / 3 passes + self-check (high_performance).",
            ),
            CapabilityStatus(
                name="reasoning.memory_grounding",
                available=True,
                backend="approved_memory_policy",
                detail="Grounding directives + unapproved-memory exclusion at prompt construction.",
            ),
        ]

    def health(self) -> HealthReport:
        return HealthReport(component=self.name, status="ok", details=self._last_analysis)
