"""Pluggable embedding backends. All return L2-normalised float32 vectors."""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Protocol

import numpy as np


def _normalise(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype="float32")
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return v / norms


class Embedder(Protocol):
    name: str

    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...
    def save(self, directory: Path) -> None: ...
    def load(self, directory: Path) -> None: ...


class TfidfEmbedder:
    """Offline baseline: TF-IDF with word unigrams+bigrams. Fit on the corpus at ingest time."""

    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        from .text import tokenize

        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True
        )

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(self.vectorizer.transform(texts).toarray())

    def save(self, directory: Path) -> None:
        with open(directory / "tfidf.pkl", "wb") as f:
            pickle.dump(self.vectorizer, f)

    def load(self, directory: Path) -> None:
        # Only load index files this app wrote itself (pickle must never read untrusted files).
        with open(directory / "tfidf.pkl", "rb") as f:
            self.vectorizer = pickle.load(f)


class FastEmbedEmbedder:
    """Local semantic embeddings via fastembed (ONNX, CPU-friendly)."""

    name = "fastembed"

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name)

    def fit(self, texts: list[str]) -> None:
        pass

    def embed(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.array(list(self.model.embed(texts))))

    def save(self, directory: Path) -> None:
        pass

    def load(self, directory: Path) -> None:
        pass


class OpenAIEmbedder:
    name = "openai"

    def __init__(self, model: str, api_key: str | None, base_url: str | None) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def fit(self, texts: list[str]) -> None:
        pass

    def embed(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 96):
            resp = self.client.embeddings.create(model=self.model, input=texts[i : i + 96])
            out.extend(d.embedding for d in resp.data)
        return _normalise(np.array(out))

    def save(self, directory: Path) -> None:
        pass

    def load(self, directory: Path) -> None:
        pass


def build_embedder(settings) -> Embedder:
    if settings.embedding_provider == "tfidf":
        return TfidfEmbedder()
    if settings.embedding_provider == "fastembed":
        return FastEmbedEmbedder(settings.fastembed_model)
    if settings.embedding_provider == "openai":
        return OpenAIEmbedder(settings.openai_embedding_model, settings.openai_api_key, settings.openai_base_url)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider}")
