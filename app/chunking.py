"""Split documents into overlapping, heading-aware chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


@dataclass
class Chunk:
    id: str
    document: str
    section: str
    text: str
    metadata: dict = field(default_factory=dict)


def load_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        return "\n\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) pairs. Plain text becomes one section."""
    sections: list[tuple[str, str]] = []
    heading, buf = "", []
    for line in text.splitlines():
        m = re.match(r"^#{1,6}\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf).strip()))
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf).strip()))
    return sections


def _window(text: str, size: int, overlap: int) -> list[str]:
    """Pack paragraphs into windows of at most `size` chars, with `overlap` chars carried over."""
    paragraphs: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln for ln in block.strip().splitlines() if ln.strip()]
        if lines and all(re.match(r"\s*([-*•]|\d+[.)])\s+", ln) for ln in lines):
            paragraphs.extend(ln.strip() for ln in lines)  # one list item = one paragraph
        elif lines:
            paragraphs.append(block.strip())
    pieces: list[str] = []
    for p in paragraphs:  # hard-split very long paragraphs
        while len(p) > size:
            cut = p.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            pieces.append(p[:cut].strip())
            p = p[cut:].strip()
        if p:
            pieces.append(p)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            if tail and " " in tail:
                tail = tail[tail.find(" ") + 1 :]  # start overlap on a word boundary
            current = f"{tail}\n\n{piece}".strip() if tail else piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def chunk_document(name: str, text: str, size: int = 500, overlap: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in _split_sections(text):
        for piece in _window(body, size, overlap):
            n = len(chunks)
            embed_text = f"{heading}\n{piece}" if heading else piece
            chunks.append(Chunk(id=f"{name}#{n}", document=name, section=heading, text=embed_text))
    return chunks


def load_and_chunk(docs_dir: Path, size: int = 500, overlap: int = 80) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(docs_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            chunks.extend(chunk_document(path.name, load_text(path), size, overlap))
    return chunks
