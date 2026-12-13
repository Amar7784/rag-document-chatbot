"""CLI: build the index.   python -m app.ingest [--docs data/docs]"""
import argparse
from pathlib import Path

from .config import get_settings
from .rag import RAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk, embed and index the documents.")
    parser.add_argument("--docs", type=Path, default=None, help="folder of .md/.txt/.pdf files")
    args = parser.parse_args()
    settings = get_settings()
    stats = RAGPipeline(settings).ingest(args.docs)
    print(f"Indexed {stats['documents']} documents into {stats['chunks']} chunks "
          f"({settings.embedding_provider} embeddings) -> {settings.index_dir}")


if __name__ == "__main__":
    main()
