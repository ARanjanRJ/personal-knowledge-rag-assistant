from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Iterable

@dataclass
class Chunk:
    text: str
    source: str
    locator: str

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    return re.sub(r"\s+", " ", text).strip()

def chunk_text(text: str, source: str, locator: str = "", chunk_size: int = 180, overlap: int = 35) -> list[Chunk]:
    """Split text into word windows while preserving source/page metadata."""
    if chunk_size < 1 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")
    words = clean_text(text).split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        content = " ".join(words[start:end])
        if content:
            chunks.append(Chunk(content, source, locator))
        if end == len(words):
            break
        start = end - overlap
    return chunks

def keyword_score(query: str, text: str) -> float:
    q = set(re.findall(r"[a-z0-9]+", query.lower()))
    t = set(re.findall(r"[a-z0-9]+", text.lower()))
    if not q:
        return 0.0
    return len(q & t) / len(q)

def rank_by_keyword(query: str, chunks: Iterable[Chunk], limit: int = 5) -> list[tuple[float, Chunk]]:
    if limit < 1:
        raise ValueError("limit must be positive")
    scored = [(keyword_score(query, c.text), c) for c in chunks]
    scored = [item for item in scored if item[0] > 0]
    return sorted(scored, key=lambda item: item[0], reverse=True)[:limit]

def make_citation(chunk: Chunk, index: int) -> str:
    location = f", {chunk.locator}" if chunk.locator else ""
    return f"[{index}] {chunk.source}{location}"
