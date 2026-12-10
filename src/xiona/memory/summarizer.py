"""Memory summarization: TextRank extractive graph summarizer + optional local-LLM abstractive."""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from xiona.contracts import BaseEmbedder

_SENT_SPLIT = re.compile(r"(?<=[.!?。！？؟])\s+|\n+")


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]
    return parts


class TextRankSummarizer:
    """Graph-based extractive summarization (Mihalcea & Tarau): similarity adjacency + PageRank."""

    def __init__(self, embedder: BaseEmbedder, damping: float = 0.85) -> None:
        self.embedder = embedder
        self.damping = damping

    def summarize(self, text: str, max_sentences: int = 5, max_chars: int = 1200) -> dict[str, Any]:
        sentences = split_sentences(text)
        if not sentences:
            return {"summary": "", "method": "textrank", "selected_indices": []}
        if len(sentences) <= max_sentences and len(text) <= max_chars:
            return {
                "summary": " ".join(sentences),
                "method": "textrank_passthrough",
                "selected_indices": list(range(len(sentences))),
            }
        vecs = self.embedder.embed(sentences)
        sim = np.clip(vecs @ vecs.T, 0.0, 1.0)
        np.fill_diagonal(sim, 0.0)
        # Sparsify weak edges to emphasize topical clusters.
        sim = np.where(sim > 0.08, sim, 0.0)
        row_sums = sim.sum(axis=1, keepdims=True)
        # Dangling nodes get uniform transition.
        n = len(sentences)
        transition = np.where(row_sums > 0, sim / np.maximum(row_sums, 1e-12), 1.0 / n)
        scores = np.ones(n, dtype=np.float64) / n
        for _ in range(60):
            new_scores = (1 - self.damping) / n + self.damping * (transition.T @ scores)
            if np.linalg.norm(new_scores - scores, ord=1) < 1e-6:
                scores = new_scores
                break
            scores = new_scores

        # Greedy redundancy-penalized selection (MMR over sentence graph).
        chosen: list[int] = []
        candidates = list(range(n))
        char_budget = max_chars
        while candidates and len(chosen) < max_sentences:
            best_i = None
            best_val = -1e9
            for i in candidates:
                if len(sentences[i]) > char_budget and chosen:
                    continue
                redundancy = max((float(sim[i, j]) for j in chosen), default=0.0)
                val = float(scores[i]) - 0.35 * redundancy * float(scores.max())
                if val > best_val:
                    best_val = val
                    best_i = i
            if best_i is None:
                break
            chosen.append(best_i)
            char_budget -= len(sentences[best_i]) + 1
            candidates.remove(best_i)
        chosen.sort()
        summary = " ".join(sentences[i] for i in chosen)
        return {"summary": summary[:max_chars], "method": "textrank", "selected_indices": chosen}
