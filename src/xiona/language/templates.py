"""Chat prompt templates for XIONA-native models and raw-completion fallbacks.

For GGUF models, LlamaCppBackend delegates to the model's embedded Jinja chat template
(`create_chat_completion`) so special tokens are never mismatched.
"""
from __future__ import annotations

from xiona.contracts import ChatMessage, Role

SUPPORTED_TEMPLATES = ("xiona_chatml", "chatml", "llama3", "mistral", "alpaca")


def format_prompt(messages: list[ChatMessage], template: str = "xiona_chatml") -> str:
    if template in ("xiona_chatml", "chatml", "native"):
        parts: list[str] = []
        for m in messages:
            parts.append(f"<|im_start|>{m.role.value}\n{m.content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    if template == "llama3":
        out = ["<|begin_of_text|>"]
        for m in messages:
            out.append(
                f"<|start_header_id|>{m.role.value}<|end_header_id|>\n\n{m.content.strip()}<|eot_id|>"
            )
        out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(out)

    if template == "mistral":
        system = "\n".join(m.content for m in messages if m.role == Role.SYSTEM)
        buf = "<s>"
        pending_user: list[str] = []
        if system:
            pending_user.append(system)
        for m in messages:
            if m.role == Role.USER:
                pending_user.append(m.content.strip())
            elif m.role == Role.ASSISTANT:
                user_txt = "\n\n".join(pending_user)
                buf += f"[INST] {user_txt} [/INST] {m.content.strip()}</s>"
                pending_user = []
        if pending_user:
            buf += f"[INST] {' '.join(pending_user)} [/INST]"
        return buf

    # Alpaca-style plain instruction format
    system = "\n".join(m.content for m in messages if m.role == Role.SYSTEM)
    last_user = next((m.content for m in reversed(messages) if m.role == Role.USER), "")
    return (
        "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
        f"### System:\n{system}\n\n### Instruction:\n{last_user}\n\n### Response:\n"
    )
