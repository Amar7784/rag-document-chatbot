"""Answer generators. Each takes the question + numbered passages and returns answer text."""
from __future__ import annotations

import re
from typing import Protocol

import math

from .chunking import Chunk
from .text import tokenize

REFUSAL = "I don't know based on the provided documents."

SYSTEM_PROMPT = f"""You are a support assistant that answers questions using ONLY the numbered context passages provided.
Rules:
- Base every statement on the passages. Do not use outside knowledge.
- Cite the passages you used inline with their numbers, like [1] or [2][3].
- Be concise: a few sentences, or a short list when the answer is a list.
- If the passages do not contain the answer, reply with exactly: {REFUSAL}"""


def format_context(passages: list[Chunk]) -> str:
    blocks = []
    for i, c in enumerate(passages, start=1):
        label = f"{c.document} / {c.section}" if c.section else c.document
        blocks.append(f"[{i}] ({label})\n{c.text}")
    return "\n\n".join(blocks)


def user_prompt(question: str, passages: list[Chunk]) -> str:
    return f"Context passages:\n\n{format_context(passages)}\n\nQuestion: {question}"


class AnswerGenerator(Protocol):
    name: str

    def answer(self, question: str, passages: list[Chunk]) -> str: ...


# --------------------------------------------------------------------------- extractive
def _terms(text: str) -> set[str]:
    return set(tokenize(text))


def _sentences(chunk: Chunk) -> list[str]:
    body = chunk.text
    if chunk.section and body.startswith(chunk.section):
        body = body[len(chunk.section) :]
    parts: list[str] = []
    for line in body.splitlines():
        line = line.strip().lstrip("-*• ").strip()
        if not line or line.startswith("|---"):
            continue
        parts.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line) if s.strip())
    return parts


class ExtractiveGenerator:
    """No-LLM mode: returns the retrieved sentences that best match the question, with citations."""

    name = "extractive"

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def answer(self, question: str, passages: list[Chunk]) -> str:
        q = _terms(question)
        candidates = [(rank, pos, sent, _terms(sent))
                      for rank, chunk in enumerate(passages, start=1)
                      for pos, sent in enumerate(_sentences(chunk))]
        if not q or not candidates:
            return REFUSAL
        # Weight each question term by how rare it is among the candidate sentences (IDF).
        n = len(candidates)
        weight = {t: math.log(1 + n / (1 + sum(t in c[3] for c in candidates))) for t in q}
        scored = []
        for rank, pos, sent, terms in candidates:
            score = sum(weight[t] for t in q & terms)
            if score:
                scored.append((score * (1 - 0.08 * (rank - 1)), rank, pos, sent))
        if not scored:
            return REFUSAL
        scored.sort(key=lambda s: -s[0])
        best = [s for s in scored if s[0] >= 0.6 * scored[0][0]][: self.max_sentences]
        best.sort(key=lambda s: (s[1], s[2]))  # keep document order
        return " ".join(f"{s[3].rstrip()} [{s[1]}]" for s in best)


# --------------------------------------------------------------------------- OpenAI-compatible
class OpenAIGenerator:
    name = "openai"

    def __init__(self, model: str, api_key: str | None, base_url: str | None, max_tokens: int) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.max_tokens = max_tokens

    def answer(self, question: str, passages: list[Chunk]) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt(question, passages)},
            ],
        )
        return (resp.choices[0].message.content or "").strip()


# --------------------------------------------------------------------------- Anthropic
class AnthropicGenerator:
    name = "anthropic"

    def __init__(self, model: str, api_key: str | None, max_tokens: int) -> None:
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens

    def answer(self, question: str, passages: list[Chunk]) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt(question, passages)}],
        )
        if resp.stop_reason == "refusal":
            return REFUSAL
        return "".join(b.text for b in resp.content if b.type == "text").strip()


def build_generator(settings) -> AnswerGenerator:
    p = settings.llm_provider
    if p == "extractive":
        return ExtractiveGenerator()
    if p == "openai":
        return OpenAIGenerator(settings.openai_model, settings.openai_api_key, settings.openai_base_url,
                               settings.max_answer_tokens)
    if p == "ollama":  # Ollama exposes an OpenAI-compatible API under /v1
        return OpenAIGenerator(settings.ollama_model, "ollama", settings.ollama_base_url.rstrip("/") + "/v1",
                               settings.max_answer_tokens)
    if p == "anthropic":
        return AnthropicGenerator(settings.anthropic_model, settings.anthropic_api_key, settings.max_answer_tokens)
    raise ValueError(f"Unknown LLM_PROVIDER: {p}")
