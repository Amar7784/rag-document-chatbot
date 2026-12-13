"""The RAG pipeline: ingest -> retrieve -> (refuse | generate) -> cite."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

from .chunking import load_and_chunk
from .config import Settings
from .embeddings import Embedder, build_embedder
from .llm import REFUSAL, AnswerGenerator, build_generator
from .vectorstore import VectorStore


@dataclass
class Source:
    n: int
    document: str
    section: str
    score: float
    snippet: str


@dataclass
class Answer:
    answer: str
    refused: bool
    sources: list[Source]
    top_score: float
    latency_ms: int


class RAGPipeline:
    def __init__(self, settings: Settings, embedder: Embedder | None = None,
                 generator: AnswerGenerator | None = None) -> None:
        self.settings = settings
        self.embedder = embedder or build_embedder(settings)
        self.generator = generator or build_generator(settings)
        self.store = VectorStore()

    # ------------------------------------------------------------------ indexing
    def ingest(self, docs_dir: Path | None = None) -> dict:
        docs_dir = docs_dir or self.settings.docs_dir
        chunks = load_and_chunk(docs_dir, self.settings.chunk_size, self.settings.chunk_overlap)
        if not chunks:
            raise ValueError(f"No .md, .txt or .pdf files found in {docs_dir}")
        texts = [c.text for c in chunks]
        self.embedder.fit(texts)
        vectors = self.embedder.embed(texts)
        self.store.build(chunks, vectors, info={"embedding_provider": self.embedder.name})
        index_dir = self.settings.index_dir
        self.store.save(index_dir)
        self.embedder.save(index_dir)
        return {"documents": len({c.document for c in chunks}), "chunks": len(chunks)}

    def load_or_ingest(self) -> dict:
        index_dir = self.settings.index_dir
        if VectorStore.exists(index_dir):
            store = VectorStore.load(index_dir)
            if store.info.get("embedding_provider") == self.embedder.name:
                self.store = store
                self.embedder.load(index_dir)
                return {"documents": len(self.documents()), "chunks": store.size, "loaded": True}
        return {**self.ingest(), "loaded": False}

    def documents(self) -> list[dict]:
        counts: dict[str, int] = {}
        for c in self.store.chunks:
            counts[c.document] = counts.get(c.document, 0) + 1
        return [{"name": k, "chunks": v} for k, v in sorted(counts.items())]

    # ------------------------------------------------------------------ querying
    def ask(self, question: str, top_k: int | None = None) -> Answer:
        start = time.perf_counter()
        hits = self.store.search(self.embedder.embed([question])[0], top_k or self.settings.top_k)
        top = hits[0][1] if hits else 0.0

        def done(text: str, refused: bool, sources: list[Source]) -> Answer:
            return Answer(text, refused, sources, round(top, 4), int((time.perf_counter() - start) * 1000))

        # Guardrail 1: nothing relevant enough was retrieved -> refuse without calling the LLM.
        if not hits or top < self.settings.threshold:
            return done(REFUSAL, True, [])

        passages = [c for c, _ in hits]
        text = self.generator.answer(question, passages).strip()

        # Guardrail 2: the model itself said the context doesn't cover it.
        if not text or text.rstrip(".").lower().startswith(REFUSAL.rstrip(".").lower()):
            return done(REFUSAL, True, [])

        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
        keep = cited or list(range(1, len(hits) + 1))
        sources = [
            Source(n=n, document=hits[n - 1][0].document, section=hits[n - 1][0].section,
                   score=round(hits[n - 1][1], 4), snippet=_snippet(hits[n - 1][0].text, hits[n - 1][0].section))
            for n in keep
        ]
        return done(text, False, sources)


def _snippet(text: str, section: str, limit: int = 280) -> str:
    if section and text.startswith(section):
        text = text[len(section):]
    text = re.sub(r"(^|\n)\s*([-*•]|\d+[.)])\s+", r"\1", text)  # drop list markers
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit].rsplit(" ", 1)[0] + "…"
