"""Embedding backends for XIONA memory retrieval.

1. SentenceTransformerEmbedder: real neural semantic embeddings (e.g. multilingual-e5-small),
   loaded strictly from local cache unless downloads are explicitly enabled.
2. HashedMultilingualTfidfEmbedder: honest, deterministic, incremental TF-IDF retrieval model
   combining Unicode word 1-2 grams and character 3-5 grams projected into a fixed-width signed
   hashing space. It is a *lexical* retrieval model (is_semantic_neural=False) — we never pretend
   it captures paraphrase semantics like a neural encoder, and benchmarks report both honestly.
"""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from xiona.contracts import BaseEmbedder

_WORD_RE = re.compile(r"[\w]+", re.UNICODE)
# CJK contiguous runs: also emit overlapping character bigrams so Chinese/Japanese work without
# whitespace tokenization.
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]+")


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    # Normalize Arabic-script presentation variants so Persian/Arabic retrieval matches orthography.
    text = text.replace("ي", "ی").replace("ك", "ک").replace("أ", "ا").replace("إ", "ا").replace("ٱ", "ا")
    return text


def extract_features(text: str) -> list[str]:
    norm = _normalize(text)
    feats: list[str] = []
    words = _WORD_RE.findall(norm)
    # Split CJK runs into unigrams + bigrams while keeping non-CJK words whole.
    latin_words: list[str] = []
    for w in words:
        if _CJK_RUN_RE.fullmatch(w):
            feats.extend(f"u:{ch}" for ch in w)
            feats.extend(f"b:{w[i:i+2]}" for i in range(len(w) - 1))
        else:
            latin_words.append(w)
            feats.append(f"w:{w}")
    for a, b in zip(latin_words, latin_words[1:]):
        feats.append(f"ww:{a}_{b}")
    # Character n-grams over padded non-CJK words capture morphology (German compounds,
    # Turkish suffixes, Russian inflections, Persian ezafe/plurals).
    for w in latin_words:
        if len(w) < 3:
            continue
        padded = f"^{w}$"
        for n in (3, 4, 5):
            if len(padded) >= n:
                feats.extend(f"c{n}:{padded[i:i+n]}" for i in range(len(padded) - n + 1))
    return feats


class HashedMultilingualTfidfEmbedder(BaseEmbedder):
    model_name = "xiona-hashed-multilingual-tfidf-v1"
    is_semantic_neural = False

    def __init__(self, dimension: int = 4096) -> None:
        self.dimension = dimension
        self.n_docs: int = 0
        # Sparse document-frequency counts per feature bucket: {bucket: [pos_df, neg_df]}
        self.df: dict[int, list[int]] = {}

    @staticmethod
    def _bucket(feature: str, dim: int) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % dim
        sign = 1.0 if (val >> 63) == 0 else -1.0
        return idx, sign

    def observe_documents(self, texts: list[str]) -> None:
        """Update incremental IDF statistics from newly added documents."""
        for text in texts:
            buckets: dict[int, set[int]] = {}
            for feat in set(extract_features(text)):
                idx, sign = self._bucket(feat, self.dimension)
                s = buckets.setdefault(idx, set())
                s.add(0 if sign > 0 else 1)
            for idx, signs in buckets.items():
                entry = self.df.setdefault(idx, [0, 0])
                for s in signs:
                    entry[s] += 1
            self.n_docs += 1

    def _idf(self, idx: int, sign: float) -> float:
        pos, neg = self.df.get(idx, (0, 0))
        df = pos if sign > 0 else neg
        # Smoothed Robertson/Sparck-Jones-style IDF, floor > 0 so unseen terms still carry weight.
        return math.log((1.0 + self.n_docs) / (1.0 + df)) + 1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_i, text in enumerate(texts):
            counts = Counter(extract_features(text))
            if not counts:
                continue
            max_tf = max(counts.values())
            # Accumulate TF first per bucket, then apply IDF (avoids double-counting sign collisions).
            tf_acc: dict[int, float] = {}
            signs: dict[int, float] = {}
            for feat, cnt in counts.items():
                idx, sign = self._bucket(feat, self.dimension)
                # Sublinear augmented TF
                tf = 0.5 + 0.5 * (cnt / max_tf)
                # Weight word features slightly above raw char n-grams
                weight = 1.5 if feat.startswith(("w:", "ww:", "b:")) else 0.6
                tf_acc[idx] = tf_acc.get(idx, 0.0) + tf * weight
                signs[idx] = sign
            for idx, tf_val in tf_acc.items():
                out[row_i, idx] = tf_val * self._idf(idx, signs[idx]) * signs[idx]
            norm = float(np.linalg.norm(out[row_i]))
            if norm > 0:
                out[row_i] /= norm
        return out

    def to_state(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "n_docs": self.n_docs,
            "df": {str(k): v for k, v in self.df.items()},
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "HashedMultilingualTfidfEmbedder":
        inst = cls(dimension=int(state["dimension"]))
        inst.n_docs = int(state.get("n_docs", 0))
        inst.df = {int(k): [int(v[0]), int(v[1])] for k, v in state.get("df", {}).items()}
        return inst


class SentenceTransformerEmbedder(BaseEmbedder):
    is_semantic_neural = True

    def __init__(self, model_path: Path, model_id: str, batch_size: int = 16) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_id
        self._is_e5 = "e5" in model_id.lower()
        self._model = SentenceTransformer(str(model_path), device="cpu", local_files_only=True)
        self.dimension = int(self._model.get_sentence_embedding_dimension())
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        prepared = [f"passage: {t}" if self._is_e5 else t for t in texts]
        vecs = self._model.encode(
            prepared,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        prepared = f"query: {text}" if self._is_e5 else text
        vec = self._model.encode(
            [prepared], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vec, dtype=np.float32)


def find_local_sentence_transformer(models_dir: Path) -> tuple[Path, str] | None:
    """Fail closed: third-party embedding checkpoints are not part of XIONA inference."""
    return None
