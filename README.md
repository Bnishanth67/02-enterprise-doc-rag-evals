# Enterprise Doc RAG + Retrieval Strategy Evaluations

Production-style RAG Q&A system over enterprise governance, SLA, PII, and CI/CD documents with chunk-level `[doc_id:chunk_id]` citations, relevance abstention, and an automated 4-way retrieval evaluation harness.

## Retrieval Strategy Eval Table (`12` Golden Queries)

| Strategy | Recall@3 | MRR@5 | nDCG@5 | Citation Accuracy | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `bm25_lexical` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.15 |
| `dense_vector` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.44 |
| `hybrid_rrf` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.53 |
| `hybrid_rrf_rerank` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.04 |

## Usage
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.evaluator
pytest -v
```
