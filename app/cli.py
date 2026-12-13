"""Ask a question from the terminal.   python -m app.cli "How do refunds work?" """
import sys

from .config import get_settings
from .rag import RAGPipeline


def main() -> None:
    question = " ".join(sys.argv[1:]) or input("Question: ")
    pipeline = RAGPipeline(get_settings())
    pipeline.load_or_ingest()
    result = pipeline.ask(question)
    print(f"\n{result.answer}\n")
    for s in result.sources:
        print(f"  [{s.n}] {s.document} / {s.section}  (score {s.score:.2f})")


if __name__ == "__main__":
    main()
