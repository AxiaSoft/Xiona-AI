"""Custom multilingual BPE tokenizer training & management for XIONA-native models.

Trained from scratch on provided corpora using Hugging Face `tokenizers` (byte-level BPE so
every UTF-8 script — Persian, Arabic, German, CJK, Devanagari, emoji — has zero unknown bytes
at inference time).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|unk|>",
    "<|bos|>",
    "<|eos|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|memory|>",
]


class TokenizerStats(BaseModel):
    vocab_size: int
    num_texts: int
    total_chars: int
    total_tokens: int
    training_seconds: float
    chars_per_token: float


class XionaTokenizer:
    def __init__(self, hf_tokenizer: Any) -> None:
        self._tok = hf_tokenizer
        self.vocab_size: int = int(self._tok.get_vocab_size())
        self.pad_id: int = int(self._tok.token_to_id("<|pad|>"))
        self.unk_id: int = int(self._tok.token_to_id("<|unk|>"))
        self.bos_id: int = int(self._tok.token_to_id("<|bos|>"))
        self.eos_id: int = int(self._tok.token_to_id("<|eos|>"))
        self.im_start_id: int = int(self._tok.token_to_id("<|im_start|>"))
        self.im_end_id: int = int(self._tok.token_to_id("<|im_end|>"))

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 8000,
        min_frequency: int = 2,
        output_dir: Path | None = None,
    ) -> tuple["XionaTokenizer", TokenizerStats]:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

        if vocab_size < len(SPECIAL_TOKENS) + 256:
            raise ValueError(f"vocab_size must be >= {len(SPECIAL_TOKENS) + 256} for byte-level BPE")
        t0 = time.perf_counter()
        corpus = [t for t in texts if t and t.strip()]
        if not corpus:
            raise ValueError("Cannot train tokenizer on an empty corpus.")

        # ByteLevel pre-tokenizer + full 256-byte initial alphabet guarantees 100% lossless
        # UTF-8 round-trip for ANY character (CJK, Arabic diacritics, math symbols, emoji),
        # even if never observed in the training corpus.
        tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>", byte_fallback=False))
        from tokenizers.pre_tokenizers import ByteLevel

        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
        tokenizer.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tokenizer.train_from_iterator(corpus, trainer=trainer)
        bos_id = tokenizer.token_to_id("<|bos|>")
        eos_id = tokenizer.token_to_id("<|eos|>")
        tokenizer.post_processor = processors.TemplateProcessing(
            single="<|bos|> $A <|eos|>",
            pair="<|bos|> $A <|eos|> $B:1 <|eos|>:1",
            special_tokens=[("<|bos|>", bos_id), ("<|eos|>", eos_id)],
        )
        elapsed = time.perf_counter() - t0
        inst = cls(tokenizer)
        total_chars = sum(len(t) for t in corpus)
        sample = corpus[: min(len(corpus), 512)]
        total_tokens = sum(len(tokenizer.encode(t, add_special_tokens=True).ids) for t in sample)
        sample_chars = sum(len(t) for t in sample)
        stats = TokenizerStats(
            vocab_size=inst.vocab_size,
            num_texts=len(corpus),
            total_chars=total_chars,
            total_tokens=total_tokens,
            training_seconds=round(elapsed, 4),
            chars_per_token=round(sample_chars / max(total_tokens, 1), 3),
        )
        if output_dir is not None:
            inst.save(output_dir)
            (output_dir / "tokenizer_stats.json").write_text(
                stats.model_dump_json(indent=2), encoding="utf-8"
            )
        return inst, stats

    def save(self, output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "tokenizer.json"
        self._tok.save(str(path))
        return path

    @classmethod
    def load(cls, path: Path) -> "XionaTokenizer":
        from tokenizers import Tokenizer

        tok_file = path / "tokenizer.json" if path.is_dir() else path
        if not tok_file.is_file():
            raise FileNotFoundError(f"Tokenizer file not found: {tok_file}")
        return cls(Tokenizer.from_file(str(tok_file)))

    def encode(self, text: str, add_special: bool = False) -> list[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special).ids)

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        return str(self._tok.decode(ids, skip_special_tokens=skip_special))

    def evaluate_compression(self, texts_by_lang: dict[str, list[str]]) -> dict[str, Any]:
        report: dict[str, Any] = {}
        for lang, texts in texts_by_lang.items():
            chars = sum(len(t) for t in texts)
            toks = sum(len(self.encode(t, add_special=False)) for t in texts)
            report[lang] = {
                "chars": chars,
                "tokens": toks,
                "chars_per_token": round(chars / max(toks, 1), 3),
                "fertility_tokens_per_word": round(
                    toks / max(sum(len(t.split()) for t in texts), 1), 3
                ),
            }
        return report
