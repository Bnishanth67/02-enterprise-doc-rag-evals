# Enterprise Doc RAG + Retrieval Strategy Evaluations

**Status:** `5/5 pytest passing` | **Live Interactive Demo:** `/rag` route in `06-ai-copilot-fastapi-docker`

Production-style RAG Q&A system over 6 enterprise governance, SLA, PII, and CI/CD documents (`19` section-aware chunks) with chunk-level `[doc_id:chunk_id]` citations, relevance abstention, and an automated 4-way retrieval evaluation harness.

## Retrieval Strategy Eval Table (`24` Golden & Synonym Queries)

| Strategy | Recall@3 | MRR@5 | nDCG@5 | Citation Accuracy | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25_lexical` | 0.9583 | 0.8993 | 0.9247 | 0.7083 | 0.13 |
| `dense_vector` | 0.9583 | 0.9271 | 0.9455 | 0.7083 | 0.42 |
| `hybrid_rrf` | **1.0000** | **0.9306** | **0.9484** | 0.7083 | 0.64 |
| `hybrid_rrf_rerank` | 1.0000 | 0.9097 | 0.9330 | 0.7083 | 1.01 |

## Usage
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.evaluator
pytest -v
```
