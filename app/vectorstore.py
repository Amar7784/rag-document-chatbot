"""A small persistent vector store: FAISS inner-product index + JSON metadata."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from .chunking import Chunk


class VectorStore:
    def __init__(self) -> None:
        self.index: faiss.Index | None = None
        self.chunks: list[Chunk] = []
        self.info: dict = {}

    @property
    def size(self) -> int:
        return len(self.chunks)

    def build(self, chunks: list[Chunk], vectors: np.ndarray, info: dict | None = None) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatIP(dim)  # cosine similarity on normalised vectors
        self.index.add(np.ascontiguousarray(vectors, dtype="float32"))
        self.chunks = list(chunks)
        self.info = {"dim": dim, "count": len(chunks), **(info or {})}

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if self.index is None or not self.chunks:
            return []
        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype="float32")
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        (directory / "chunks.json").write_text(
            json.dumps({"info": self.info, "chunks": [asdict(c) for c in self.chunks]}, indent=1),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        store = cls()
        store.index = faiss.read_index(str(directory / "index.faiss"))
        data = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        store.info = data["info"]
        store.chunks = [Chunk(**c) for c in data["chunks"]]
        return store

    @staticmethod
    def exists(directory: Path) -> bool:
        return (directory / "index.faiss").exists() and (directory / "chunks.json").exists()
