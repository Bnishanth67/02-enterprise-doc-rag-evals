"""Four retrieval strategies: BM25, Dense Vector, Hybrid RRF, and Hybrid + Rerank."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Protocol

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.ingest import DocumentChunk


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


@dataclass
class RetrievalHit:
    chunk: DocumentChunk
    score: float
    strategy: str


class BaseRetriever(Protocol):
    name: str

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalHit]: ...


class BM25Retriever:
    name = "bm25_lexical"

    def __init__(self, chunks: List[DocumentChunk]) -> None:
        self.chunks = chunks
        self._corpus_tokens = [
            _tokenize(f"{c.source_title} {c.section} {c.text}") for c in chunks
        ]
        self._bm25 = BM25Okapi(self._corpus_tokens)

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalHit]:
        q_tokens = _tokenize(query)
        scores = self._bm25.get_scores(q_tokens)
        ranked = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievalHit(chunk=self.chunks[i], score=float(scores[i]), strategy=self.name)
            for i in ranked
        ]


class DenseVectorRetriever:
    """LSA/SVD dense semantic vector retriever using cosine similarity."""

    name = "dense_vector"

    def __init__(self, chunks: List[DocumentChunk], n_components: int = 64) -> None:
        self.chunks = chunks
        texts = [f"{c.source_title}. {c.section}. {c.text}" for c in chunks]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, stop_words="english"
        )
        tfidf = self._vectorizer.fit_transform(texts)
        k = min(n_components, max(2, min(tfidf.shape) - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=42)
        dense = self._svd.fit_transform(tfidf)
        self._doc_vectors = normalize(dense)

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalHit]:
        q_tfidf = self._vectorizer.transform([query])
        q_vec = normalize(self._svd.transform(q_tfidf))
        sims = (self._doc_vectors @ q_vec.T).ravel()
        ranked = np.argsort(sims)[::-1][:top_k]
        return [
            RetrievalHit(chunk=self.chunks[i], score=float(sims[i]), strategy=self.name)
            for i in ranked
        ]


class HybridRRFRetriever:
    """Reciprocal Rank Fusion combining BM25 lexical and Dense vector rankings."""

    name = "hybrid_rrf"

    def __init__(
        self,
        bm25: BM25Retriever,
        dense: DenseVectorRetriever,
        rrf_k: int = 60,
    ) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalHit]:
        pool_k = max(top_k * 3, 12)
        bm25_hits = self.bm25.retrieve(query, top_k=pool_k)
        dense_hits = self.dense.retrieve(query, top_k=pool_k)

        rrf_scores: Dict[tuple, float] = {}
        chunk_map: Dict[tuple, DocumentChunk] = {}

        for rank, hit in enumerate(bm25_hits, start=1):
            key = (hit.chunk.doc_id, hit.chunk.chunk_id)
            chunk_map[key] = hit.chunk
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)

        for rank, hit in enumerate(dense_hits, start=1):
            key = (hit.chunk.doc_id, hit.chunk.chunk_id)
            chunk_map[key] = hit.chunk
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank)

        sorted_keys = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[
            :top_k
        ]
        return [
            RetrievalHit(chunk=chunk_map[k], score=float(score), strategy=self.name)
            for k, score in sorted_keys
        ]


class HybridRerankRetriever:
    """Hybrid RRF + cross-feature bigram/title/exact-phrase reranker."""

    name = "hybrid_rrf_rerank"

    def __init__(self, hybrid: HybridRRFRetriever) -> None:
        self.hybrid = hybrid

    def _rerank_score(self, query: str, hit: RetrievalHit) -> float:
        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return hit.score
        title_tokens = set(_tokenize(f"{hit.chunk.source_title} {hit.chunk.section}"))
        body_tokens = set(_tokenize(hit.chunk.text))

        title_overlap = len(q_tokens & title_tokens) / len(q_tokens)
        body_overlap = len(q_tokens & body_tokens) / len(q_tokens)

        q_words = _tokenize(query)
        q_bigrams = {
            f"{q_words[i]} {q_words[i+1]}" for i in range(max(0, len(q_words) - 1))
        }
        c_words = _tokenize(hit.chunk.text)
        c_bigrams = {
            f"{c_words[i]} {c_words[i+1]}" for i in range(max(0, len(c_words) - 1))
        }
        bigram_overlap = (
            len(q_bigrams & c_bigrams) / len(q_bigrams) if q_bigrams else 0.0
        )

        return (
            hit.score * 10.0
            + 0.45 * body_overlap
            + 0.35 * title_overlap
            + 0.25 * bigram_overlap
        )

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievalHit]:
        candidates = self.hybrid.retrieve(query, top_k=max(top_k * 3, 12))
        reranked = sorted(
            candidates, key=lambda h: self._rerank_score(query, h), reverse=True
        )[:top_k]
        return [
            RetrievalHit(
                chunk=h.chunk,
                score=float(self._rerank_score(query, h)),
                strategy=self.name,
            )
            for h in reranked
        ]
