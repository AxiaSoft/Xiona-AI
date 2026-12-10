# 04 — Reasoning Engine

**Source:** `src/xiona/reasoning/engine.py`
**Primary class:** `ReasoningEngine(XionaComponent, BaseReasoningEngine)`
**Status:** ✅ Available

## Responsibility
Classifies each user request and produces an explicit, profile-aware deliberation plan and grounding directive for the Language Processing Engine—without burning hidden tokens on uncontrolled chain-of-thought loops on low-end hardware.

## Public Interface
```python
reasoning = ReasoningEngine()
signals: dict = reasoning.classify(query: str, memories: list[RetrievedMemory])
steps: list[str] = reasoning.plan(query: str, context: list[str], max_passes: int = 1)
directive, steps = reasoning.build_directive(
    query: str, memories: list[RetrievedMemory], max_passes: int
) -> tuple[str, list[str]]
```

## Task Classes & Directives
- **Factual / grounded lookup:** when approved memories are present, prioritize retrieved facts, cite them naturally, and state explicitly when evidence is missing rather than guessing.
- **Quantitative / arithmetic:** compute digit-by-digit and verify before outputting a concise result.
- **Code / technical:** produce runnable, minimal, secure code; respect user-stated preferences stored in personal memory.
- **Multilingual / translation:** preserve native script, register, and RTL conventions (`multilingual.response_directive`).
- **Open-ended / planning:** structured steps bounded by `ProfileSpec.reasoning_passes` (Profile A: 1–2 passes; Profile B/C: deeper decomposition).

## Honesty Boundaries
- On 0.5B external models, prompt-level deliberation improves structure and grounding but **cannot override model capacity limits** (e.g. Persian grammar or 3-digit multiplication at high temperature).
- Reasoning steps taken are surfaced transparently in `meta.reasoning_steps` and stored in assistant message metadata.

## Tests & Verification
- Exercised in all `test_api.py` chat turns; `meta.reasoning_steps` asserted in streaming smoke tests and rendered in the Chat panel inspector.
