from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from core import Chunk

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_INDEX_DIR = Path.home() / ".personal_knowledge_rag"

class LocalVectorStore:
    """Local semantic index with optional disk persistence.

    Document text and normalized embeddings are stored locally in a NumPy archive.
    The embedding model itself is loaded on demand and is not copied into the index.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, encoder=None):
        if encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is required. Install the project requirements first."
                ) from exc
            encoder = SentenceTransformer(model_name)
        self.model = encoder
        self.model_name = model_name
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None

    def add(self, chunks: Sequence[Chunk]) -> None:
        if not chunks:
            return
        texts = [chunk.text for chunk in chunks]
        vectors = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("The embedding model returned an invalid vector matrix.")
        if self.vectors is not None and vectors.shape[1] != self.vectors.shape[1]:
            raise ValueError("Embedding dimensions do not match the existing index.")
        self.chunks.extend(chunks)
        self.vectors = vectors if self.vectors is None else np.vstack([self.vectors, vectors])

    def search(self, query: str, top_k: int = 5) -> list[tuple[float, Chunk]]:
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        if not query.strip() or not self.chunks or self.vectors is None:
            return []
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = self.vectors @ q
        order = np.argsort(scores)[::-1][:top_k]
        return [(float(scores[i]), self.chunks[int(i)]) for i in order]

    def save(self, index_dir: str | Path = DEFAULT_INDEX_DIR) -> Path:
        """Persist the index atomically to a local directory."""
        if self.vectors is None or not self.chunks:
            raise ValueError("Cannot save an empty knowledge base.")
        target = Path(index_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        archive_path = target / "knowledge_index.npz"
        temp_path = target / "knowledge_index.tmp.npz"
        metadata = [
            {"text": chunk.text, "source": chunk.source, "locator": chunk.locator}
            for chunk in self.chunks
        ]
        try:
            with temp_path.open("wb") as handle:
                np.savez_compressed(
                    handle,
                    vectors=np.asarray(self.vectors, dtype=np.float32),
                    metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
                    model_name=np.asarray(self.model_name),
                )
            os.replace(temp_path, archive_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()
        return archive_path

    @classmethod
    def load(cls, index_dir: str | Path = DEFAULT_INDEX_DIR, encoder=None) -> "LocalVectorStore":
        """Load a previously saved index. Uses allow_pickle=False for safer loading."""
        archive_path = Path(index_dir).expanduser() / "knowledge_index.npz"
        if not archive_path.is_file():
            raise FileNotFoundError(f"No saved knowledge base found at {archive_path}")
        with np.load(archive_path, allow_pickle=False) as archive:
            vectors = np.asarray(archive["vectors"], dtype=np.float32)
            metadata = json.loads(str(archive["metadata"].item()))
            model_name = str(archive["model_name"].item())
        if vectors.ndim != 2 or len(metadata) != vectors.shape[0]:
            raise ValueError("Saved index is incomplete or has mismatched metadata.")
        chunks = [Chunk(**item) for item in metadata]
        store = cls(model_name=model_name, encoder=encoder)
        store.chunks = chunks
        store.vectors = vectors
        return store

def generate_answer(
    question: str,
    retrieved: list[tuple[float, Chunk]],
    provider: str,
    api_key: str = "",
    ollama_url: str = "http://localhost:11434",
    model: str = "llama3.2",
) -> str:
    """Generate a grounded answer with Groq-compatible API or local Ollama."""
    if not retrieved:
        return "I couldn't find relevant passages in your knowledge base. Try adding a source or rephrasing the question."
    context = "\n\n".join(
        f"[{i}] Source: {chunk.source} ({chunk.locator})\n{chunk.text}"
        for i, (_, chunk) in enumerate(retrieved, 1)
    )
    prompt = f"""Answer the user's question using ONLY the source excerpts below.
If the sources do not contain the answer, say that the knowledge base does not provide enough information.
Cite factual claims using the bracket labels exactly, such as [1] or [2]. Never invent a citation.

SOURCE EXCERPTS:
{context}

QUESTION:
{question}
"""
    if provider == "Groq":
        if not api_key:
            raise ValueError("Add a Groq API key or choose Ollama.")
        from openai import OpenAI
        client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")
        response = client.chat.completions.create(
            model=model or "llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": "You are a careful personal knowledge assistant. Ground every factual answer in the supplied excerpts and cite sources."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or "The model returned an empty answer."
    if provider == "Ollama":
        import requests
        response = requests.post(
            f"{ollama_url.rstrip('/')}/api/chat",
            json={"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False},
            timeout=180,
        )
        response.raise_for_status()
        return response.json().get("message", {}).get("content", "Ollama returned an empty answer.")
    raise ValueError("Choose Groq or Ollama.")
