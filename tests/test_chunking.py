from app.chunking import chunk_document

DOC = """# Title
Intro paragraph.

## Section A
""" + "\n\n".join(f"Sentence number {i} about section A with some filler words." for i in range(30)) + """

## Section B
- first item
- second item
"""


def test_chunks_respect_size_and_keep_headings():
    chunks = chunk_document("doc.md", DOC, size=300, overlap=50)
    assert len(chunks) > 3
    assert all(len(c.text) <= 300 + len(c.section) + 1 for c in chunks)
    assert {c.section for c in chunks} == {"Title", "Section A", "Section B"}
    assert all(c.text.startswith(c.section) for c in chunks)


def test_chunks_overlap():
    chunks = [c for c in chunk_document("doc.md", DOC, size=300, overlap=80) if c.section == "Section A"]
    first_tail = chunks[0].text[-40:]
    assert first_tail.split()[-1] in chunks[1].text


def test_chunk_ids_are_unique_and_stable():
    a = chunk_document("doc.md", DOC, size=300, overlap=50)
    b = chunk_document("doc.md", DOC, size=300, overlap=50)
    assert [c.id for c in a] == [c.id for c in b]
    assert len({c.id for c in a}) == len(a)
