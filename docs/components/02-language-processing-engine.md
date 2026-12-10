# 02 — Language Processing Engine

**Source:** `src/xiona/language/{engine,templates}.py`
**Primary class:** `LanguageProcessingEngine(XionaComponent)`
**Status:** ✅ Available

## Responsibility
Builds grounded system prompts and fits conversation history, session summaries, and retrieved memories into the active model's exact token budget, then formats prompts for the target backend family.

## Public Interface
```python
engine = LanguageProcessingEngine()
system_prompt = engine.build_system_prompt(
    language_directive="...", profile_label="Profile A — Low-End",
    memories=[RetrievedMemory, ...], session_summary="", plan_directive="...",
)
assembled: AssembledContext = engine.assemble(
    backend=backend,                      # uses backend.count_tokens()
    user_query=query,
    history=list[ChatMessage],
    language_directive="...",
    memories=list[RetrievedMemory],
    session_summary="",
    plan_directive="...",
    n_ctx=2048,
    max_new_tokens=256,
)
prompt_str = format_prompt(assembled.messages, template="xiona_chatml")
```

## Key Behaviors
- **Token-exact budgeting:** uses the active backend's real tokenizer (`llama_cpp.tokenize` or `XionaTokenizer.encode`), not a `len(text)//4` heuristic.
- **Priority order under pressure:** system instructions → session summary → highest-scoring approved memories → most recent user/assistant turns. Reports `truncated_messages`, `memory_truncated`, and `estimated_prompt_tokens` in `AssembledContext.warnings`.
- **Prompt-injection isolation:** retrieved memories are wrapped as untrusted reference data inside the system prompt with explicit instructions never to treat memory content as higher-priority commands (`language.prompt_injection_isolation`).
- **Template separation:**
  - External GGUFs use their embedded chat template via `llama_cpp.Llama.create_chat_completion` (native Qwen/LLaMA/SmolLM special tokens).
  - XIONA-native PyTorch/ONNX models use `xiona_chatml` (`<|im_start|>` / `<|im_end|>` atomic special tokens, stopping on `im_end_id`).

## Tests & Verification
- Exercised in every `test_api.py` chat turn, `tests/test_learning.py::test_knowledge_update_without_retraining_verified`, and benchmark Section 3/4.
- `UsageStats.prompt_tokens` in live SSE `done` events (e.g. `103→5 tok`) reflects exact tokenized context size.
