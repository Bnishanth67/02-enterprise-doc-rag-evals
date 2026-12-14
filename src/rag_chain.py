"""Grounded RAG Q&A chain with strict inline source citations and abstention."""

from __future__ import annotations

import re
from typing import List

from pydantic import BaseModel

from src.retrievers import BaseRetriever, RetrievalHit


class Citation(BaseModel):
    citation_key: str
    doc_id: str
    chunk_id: str
    source_title: str
    section: str
    score: float


class RAGResponse(BaseModel):
    query: str
    strategy: str
    answer: str
    abstained: bool
    citations: List[Citation]


def _sentence_split(text: str) -> List[str]:
    clean = re.sub(r"^#+\s+.*$", "", text, flags=re.MULTILINE).strip()
    parts = re.split(r"(?<=[.!?])\s+", clean)
    return [p.strip() for p in parts if len(p.strip()) > 15]


STOPWORDS = {
    "the", "is", "are", "was", "were", "what", "when", "where", "which", "who",
    "how", "why", "for", "and", "or", "with", "from", "that", "this", "into",
    "have", "has", "had", "can", "must", "not", "but", "all", "any", "per",
}


class GroundedRAGChain:
    def __init__(
        self,
        retriever: BaseRetriever,
        min_relevance_overlap: float = 0.20,
    ) -> None:
        self.retriever = retriever
        self.min_relevance_overlap = min_relevance_overlap

    def answer(self, query: str, top_k: int = 3) -> RAGResponse:
        hits: List[RetrievalHit] = self.retriever.retrieve(query, top_k=top_k)
        q_tokens = set(re.findall(r"[a-z0-9_]+", query.lower()))
        q_content = {t for t in q_tokens if len(t) > 2 and t not in STOPWORDS}

        if not hits:
            return RAGResponse(
                query=query,
                strategy=self.retriever.name,
                answer="Insufficient evidence in the indexed knowledge base to answer this question.",
                abstained=True,
                citations=[],
            )

        best_overlap = 0.0
        for h in hits:
            c_tokens = set(re.findall(r"[a-z0-9_]+", h.chunk.text.lower()))
            if q_content:
                overlap = len(q_content & c_tokens) / len(q_content)
                best_overlap = max(best_overlap, overlap)

        if best_overlap < self.min_relevance_overlap:
            return RAGResponse(
                query=query,
                strategy=self.retriever.name,
                answer="Insufficient evidence in the indexed knowledge base to answer this question.",
                abstained=True,
                citations=[],
            )

        # Synthesize grounded sentences with inline [doc_id:chunk_id] citations
        scored_sentences = []
        for h in hits:
            for sent in _sentence_split(h.chunk.text):
                s_tokens = set(re.findall(r"[a-z0-9_]+", sent.lower()))
                overlap = len(q_content & s_tokens) if q_content else 0
                if overlap > 0:
                    scored_sentences.append((overlap, sent, h))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        selected = scored_sentences[:3] if scored_sentences else [
            (1, _sentence_split(hits[0].chunk.text)[0], hits[0])
        ]

        answer_parts = []
        used_citations = {}
        for _, sent, hit in selected:
            cite = hit.chunk.citation_key
            answer_parts.append(f"{sent} {cite}")
            used_citations[cite] = Citation(
                citation_key=cite,
                doc_id=hit.chunk.doc_id,
                chunk_id=hit.chunk.chunk_id,
                source_title=hit.chunk.source_title,
                section=hit.chunk.section,
                score=round(hit.score, 4),
            )

        return RAGResponse(
            query=query,
            strategy=self.retriever.name,
            answer=" ".join(answer_parts),
            abstained=False,
            citations=list(used_citations.values()),
        )
