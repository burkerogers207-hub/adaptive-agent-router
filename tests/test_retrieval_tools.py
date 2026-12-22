import pytest

from adaptive_agent_router.corpus import build_corpus
from adaptive_agent_router.retrieval import HybridRetriever, tokenize
from adaptive_agent_router.tools import build_default_registry, calculator, unit_convert


@pytest.fixture(scope="module")
def retriever():
    return HybridRetriever(build_corpus())


def test_tokenize_strips_stopwords():
    assert tokenize("What is the ISA allowance?") == ["isa", "allowance"]


def test_retrieval_finds_relevant_doc(retriever):
    hits = retriever.search("What does the knowledge base say about the ISA Allowance?", top_k=3)
    assert hits and hits[0].document.doc_id == "finance-0"
    assert hits[0].rank == 1


def test_retrieval_scores_populated(retriever):
    hits = retriever.search("Elizabeth line stations", top_k=3)
    assert hits[0].bm25_score > 0
    assert hits[0].vector_score > 0


def test_empty_query_returns_nothing(retriever):
    assert retriever.search("the a an") == []


def test_empty_corpus_rejected():
    with pytest.raises(ValueError):
        HybridRetriever([])


def test_calculator_exact():
    assert calculator("1450 * 37 + 320")["result"] == 1450 * 37 + 320
    assert calculator("(10 + 5) / 3")["result"] == 5.0


def test_calculator_rejects_code():
    with pytest.raises((ValueError, SyntaxError)):
        calculator("__import__('os').system('ls')")


def test_unit_convert():
    assert unit_convert(100, "km", "mile")["result"] == pytest.approx(62.1371)
    assert unit_convert(0, "c", "f")["result"] == 32.0
    with pytest.raises(ValueError):
        unit_convert(1, "km", "kg")


def test_registry(retriever):
    registry = build_default_registry(retriever)
    assert set(registry.names()) == {"calculator", "unit_convert", "corpus_search"}
    with pytest.raises(KeyError):
        registry.get("nope")
    hits = registry.get("corpus_search").fn(query="speed of light", top_k=2)
    assert hits and "doc_id" in hits[0]
