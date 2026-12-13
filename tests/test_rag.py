from app.llm import REFUSAL
from app.rag import RAGPipeline
from app.vectorstore import VectorStore


class FakeLLM:
    """Stands in for a real model so tests need no API key."""

    name = "fake"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    def answer(self, question, passages):
        self.calls += 1
        return self.reply


def test_ingest_builds_and_persists_index(settings):
    stats = RAGPipeline(settings).ingest()
    assert stats["documents"] == 5 and stats["chunks"] > 10
    assert VectorStore.exists(settings.index_dir)

    reloaded = RAGPipeline(settings)
    assert reloaded.load_or_ingest()["loaded"] is True
    assert reloaded.store.size == stats["chunks"]


def test_answers_with_citations_from_the_right_document(settings):
    p = RAGPipeline(settings)
    p.ingest()
    result = p.ask("How much does the Team plan cost?")
    assert not result.refused
    assert "$49" in result.answer
    assert "[1]" in result.answer
    assert result.sources[0].document == "pricing-and-plans.md"


def test_refuses_off_topic_questions_without_calling_the_llm(settings):
    llm = FakeLLM("should not be used")
    p = RAGPipeline(settings, generator=llm)
    p.ingest()
    result = p.ask("Who won the 2022 FIFA World Cup?")
    assert result.refused and result.answer == REFUSAL and result.sources == []
    assert llm.calls == 0


def test_model_refusal_is_reported_as_refused(settings):
    p = RAGPipeline(settings, generator=FakeLLM(REFUSAL))
    p.ingest()
    result = p.ask("Is there a discount for nonprofits on annual plans?")
    assert result.refused and result.sources == []


def test_only_cited_sources_are_returned(settings):
    p = RAGPipeline(settings, generator=FakeLLM("Refunds are possible within 30 days [2]."))
    p.ingest()
    result = p.ask("Can I get a refund on an annual plan?")
    assert [s.n for s in result.sources] == [2]


def test_ignores_citations_that_point_nowhere(settings):
    p = RAGPipeline(settings, generator=FakeLLM("Something [99]."))
    p.ingest()
    result = p.ask("Can I get a refund on an annual plan?")
    assert len(result.sources) == settings.top_k  # falls back to all retrieved passages
