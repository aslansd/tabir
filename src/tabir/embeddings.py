from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

_WORD_RE = re.compile(r"[a-z0-9]+")


class EmbeddingBackend(ABC):
    """Unified text embedding interface for the semantic feature dictionary."""

    model_id: str
    dim: int

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalized document embeddings with shape [N, dim]."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Return a single L2-normalized query embedding with shape [dim]."""


class DeterministicMockEmbedder(EmbeddingBackend):
    """Zero-weight hashed token + n-gram embedder for fast offline unit tests."""

    def __init__(self, dim: int = 256) -> None:
        self.model_id = "mock-deterministic-embedder"
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = _WORD_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec

        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"g:{tok[i : i + 3]}", 0.5))

        for feat, weight in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 1e-12 else vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._encode_one(t) for t in texts], axis=0)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode_one(text)


class EmbeddingGemma2Backend(EmbeddingBackend):
    """Local EmbeddingGemma 2 / EmbeddingGemma encoder with Matryoshka truncation."""

    def __init__(
        self,
        model_source: str | Path = "models/embeddinggemma-2",
        dim: int = 256,
        local_files_only: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                'sentence-transformers is required for EmbeddingGemma 2. '
                'Install with: pip install "tabir[search]"'
            ) from exc

        self.model_id = str(model_source)
        self.dim = dim
        self._model = SentenceTransformer(
            self.model_id,
            truncate_dim=dim,
            local_files_only=local_files_only,
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        formatted = [f"title: none | text: {t}" for t in texts]
        vecs = self._model.encode(
            formatted,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self._model.encode(
            [f"task: search result | query: {text}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vec, dtype=np.float32)