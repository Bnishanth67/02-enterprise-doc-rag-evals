"""Tests for document chunking, retrieval strategies, citations, and eval harness."""

from pathlib import Path

from src.evaluator import evaluate_all_strategies
from src.ingest import load_corpus
from src.rag_chain import GroundedRAGChain
from src.retrievers import (
    BM25Retriever,
    DenseVectorRetriever,
    HybridRerankRetriever,
    HybridRRFRetriever,
)

DOCS_DIR = Path("data/docs")
EVAL_QA = Path("data/eval_qa.json")


def test_corpus_loads_and_chunks():
    chunks = load_corpus(DOCS_DIR)
    assert len(chunks) >= 12
    assert all(c.citation_key.startswith("[") for c in chunks)


def test_all_four_retrievers_return_hits():
    chunks = load_corpus(DOCS_DIR)
    bm25 = BM25Retriever(chunks)
    dense = DenseVectorRetriever(chunks)
    hybrid = HybridRRFRetriever(bm25, dense)
    rerank = HybridRerankRetriever(hybrid)

    for ret in [bm25, dense, hybrid, rerank]:
        hits = ret.retrieve("What is the P1 incident response SLA?", top_k=3)
        assert len(hits) == 3


def test_rag_cites_sources_and_abstains_on_unrelated():
    chunks = load_corpus(DOCS_DIR)
    bm25 = BM25Retriever(chunks)
    dense = DenseVectorRetriever(chunks)
    rerank = HybridRerankRetriever(HybridRRFRetriever(bm25, dense))
    chain = GroundedRAGChain(rerank)

    good = chain.answer("What is the maximum Snowflake query timeout for BI dashboards?")
    assert not good.abstained
    assert len(good.citations) >= 1
    assert "[" in good.answer

    bad = chain.answer("What is the recipe for chocolate chip cookies on Mars?")
    assert bad.abstained
    assert bad.citations == []


def test_eval_harness_runs_cleanly(tmp_path: Path):
    out = tmp_path / "eval.json"
    summary = evaluate_all_strategies(DOCS_DIR, EVAL_QA, out)
    assert set(summary.keys()) == {
        "bm25_lexical",
        "dense_vector",
        "hybrid_rrf",
        "hybrid_rrf_rerank",
    }
    assert out.exists()
