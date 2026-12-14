"""Automated RAG evaluation harness comparing all 4 retrieval strategies."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

from src.ingest import load_corpus
from src.rag_chain import GroundedRAGChain
from src.retrievers import (
    BM25Retriever,
    DenseVectorRetriever,
    HybridRerankRetriever,
    HybridRRFRetriever,
)


def compute_ndcg(retrieved_docs: List[str], relevant_docs: set, k: int) -> float:
    dcg = 0.0
    seen = set()
    for i, doc_id in enumerate(retrieved_docs[:k], start=1):
        if doc_id in relevant_docs and doc_id not in seen:
            dcg += 1.0 / math.log2(i + 1)
            seen.add(doc_id)
    ideal_hits = min(len(relevant_docs), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_all_strategies(
    docs_dir: Path = Path("data/docs"),
    eval_qa_path: Path = Path("data/eval_qa.json"),
    out_path: Path = Path("docs/eval_results.json"),
) -> Dict[str, dict]:
    chunks = load_corpus(docs_dir)
    qa_items = json.loads(eval_qa_path.read_text(encoding="utf-8"))

    bm25 = BM25Retriever(chunks)
    dense = DenseVectorRetriever(chunks)
    hybrid = HybridRRFRetriever(bm25, dense)
    rerank = HybridRerankRetriever(hybrid)

    strategies = [bm25, dense, hybrid, rerank]
    summary: Dict[str, dict] = {}

    for strat in strategies:
        chain = GroundedRAGChain(strat)
        recall_at_3_scores = []
        mrr_scores = []
        ndcg_scores = []
        citation_hits = []
        latencies_ms = []

        for item in qa_items:
            relevant = set(item["expected_docs"])
            t0 = time.perf_counter()
            hits = strat.retrieve(item["query"], top_k=5)
            resp = chain.answer(item["query"], top_k=3)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            hit_docs = [h.chunk.doc_id for h in hits]
            recall_at_3_scores.append(1.0 if any(d in relevant for d in hit_docs[:3]) else 0.0)

            rr = 0.0
            for rank, d in enumerate(hit_docs, start=1):
                if d in relevant:
                    rr = 1.0 / rank
                    break
            mrr_scores.append(rr)
            ndcg_scores.append(compute_ndcg(hit_docs, relevant, k=5))

            cited_docs = {c.doc_id for c in resp.citations}
            citation_hits.append(
                1.0 if (cited_docs & relevant) and not resp.abstained else 0.0
            )

        n = len(qa_items)
        summary[strat.name] = {
            "queries_evaluated": n,
            "recall_at_3": round(sum(recall_at_3_scores) / n, 4),
            "mrr_at_5": round(sum(mrr_scores) / n, 4),
            "ndcg_at_5": round(sum(ndcg_scores) / n, 4),
            "citation_accuracy": round(sum(citation_hits) / n, 4),
            "avg_latency_ms": round(sum(latencies_ms) / n, 2),
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def format_markdown_table(summary: Dict[str, dict]) -> str:
    lines = [
        "| Strategy | Recall@3 | MRR@5 | nDCG@5 | Citation Accuracy | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, m in summary.items():
        lines.append(
            f"| `{name}` | {m['recall_at_3']:.4f} | {m['mrr_at_5']:.4f} | "
            f"{m['ndcg_at_5']:.4f} | {m['citation_accuracy']:.4f} | {m['avg_latency_ms']:.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval strategies.")
    parser.add_argument("--docs", type=Path, default=Path("data/docs"))
    parser.add_argument("--qa", type=Path, default=Path("data/eval_qa.json"))
    parser.add_argument("--out", type=Path, default=Path("docs/eval_results.json"))
    args = parser.parse_args()

    summary = evaluate_all_strategies(args.docs, args.qa, args.out)
    print(format_markdown_table(summary))


if __name__ == "__main__":
    main()
