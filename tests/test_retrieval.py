import pytest
from conftest import FakeEmbedder

from docqa.retrieval import Retriever, rrf, tokenize


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The deployments on Fridays") == ["deploy", "friday"]
    assert tokenize("SEV-1 incident") == ["sev-1", "incident"]


def test_bm25_finds_exact_keywords(bm25_retriever):
    top = bm25_retriever.search("ClickHouse", k=1, method="bm25")[0]
    assert top.chunk.title == "Architecture Overview > Data stores"


def test_bm25_returns_nothing_for_unknown_words(bm25_retriever):
    assert bm25_retriever.search("zzqx", method="bm25") == []


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert fused[0][0] == 1  # ranked high in both lists
    assert {i for i, _ in fused} == {1, 2, 3, 4}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_dense_handles_paraphrase_that_bm25_misses(bm25_retriever, hybrid_retriever):
    q = "How do I undo a bad release?"
    bm25_titles = [h.chunk.title for h in bm25_retriever.search(q, k=3, method="bm25")]
    assert "Deployment Process > Rollback" not in bm25_titles
    hybrid_titles = [h.chunk.title for h in hybrid_retriever.search(q, k=3, method="hybrid")]
    assert "Deployment Process > Rollback" in hybrid_titles


def test_hybrid_falls_back_to_bm25_without_embeddings(bm25_retriever):
    hits = bm25_retriever.search("rollback", method="hybrid")
    assert hits and hits[0].chunk.title == "Deployment Process > Rollback"


def test_dense_without_embeddings_errors(bm25_retriever):
    with pytest.raises(RuntimeError, match="embedding"):
        bm25_retriever.search("x", method="dense")


def test_save_and_load_roundtrip(tmp_path, hybrid_retriever):
    hybrid_retriever.save(tmp_path / "idx")
    loaded = Retriever.load(tmp_path / "idx", embedder=FakeEmbedder())
    q = "who approves payment changes"
    assert [h.chunk.id for h in loaded.search(q)] == [h.chunk.id for h in hybrid_retriever.search(q)]


def test_load_rejects_different_embedding_model(tmp_path, hybrid_retriever):
    hybrid_retriever.save(tmp_path / "idx")
    other = FakeEmbedder()
    other.name = "another-model"
    with pytest.raises(ValueError, match="Re-index"):
        Retriever.load(tmp_path / "idx", embedder=other)


def test_load_missing_index(tmp_path):
    with pytest.raises(FileNotFoundError, match="docqa index"):
        Retriever.load(tmp_path)
