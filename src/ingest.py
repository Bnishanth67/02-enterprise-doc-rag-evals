"""Document ingestion and section-aware chunking with citation metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    chunk_id: str
    source_title: str
    section: str
    text: str
    char_start: int
    char_end: int

    @property
    def citation_key(self) -> str:
        return f"[{self.doc_id}:{self.chunk_id}]"


def _extract_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def chunk_markdown(
    doc_id: str,
    text: str,
    max_chars: int = 480,
    overlap_chars: int = 80,
) -> List[DocumentChunk]:
    """Split markdown into section-aware chunks preserving headings and offsets."""
    source_title = _extract_title(text, doc_id)
    sections = re.split(r"(?=^##\s+)", text, flags=re.MULTILINE)

    chunks: List[DocumentChunk] = []
    chunk_idx = 0
    cursor = 0

    for sec in sections:
        sec_clean = sec.strip()
        if not sec_clean:
            continue
        lines = sec_clean.splitlines()
        section_name = (
            lines[0][3:].strip() if lines[0].startswith("## ") else "Overview"
        )

        if len(sec_clean) <= max_chars:
            chunk_idx += 1
            start = text.find(sec_clean, cursor)
            if start == -1:
                start = cursor
            end = start + len(sec_clean)
            cursor = end
            chunks.append(
                DocumentChunk(
                    doc_id=doc_id,
                    chunk_id=f"c{chunk_idx:02d}",
                    source_title=source_title,
                    section=section_name,
                    text=sec_clean,
                    char_start=start,
                    char_end=end,
                )
            )
        else:
            step = max(100, max_chars - overlap_chars)
            for pos in range(0, len(sec_clean), step):
                piece = sec_clean[pos : pos + max_chars].strip()
                if not piece:
                    continue
                chunk_idx += 1
                chunks.append(
                    DocumentChunk(
                        doc_id=doc_id,
                        chunk_id=f"c{chunk_idx:02d}",
                        source_title=source_title,
                        section=section_name,
                        text=piece,
                        char_start=cursor + pos,
                        char_end=cursor + pos + len(piece),
                    )
                )
            cursor += len(sec_clean)

    return chunks


def load_corpus(docs_dir: Path = Path("data/docs")) -> List[DocumentChunk]:
    """Load and chunk all markdown documents from `docs_dir`."""
    all_chunks: List[DocumentChunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        doc_id = path.stem
        content = path.read_text(encoding="utf-8")
        all_chunks.extend(chunk_markdown(doc_id, content))
    return all_chunks
