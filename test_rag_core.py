import pytest
from core import Chunk, clean_text, chunk_text, keyword_score, rank_by_keyword, make_citation

def test_clean_text_collapses_whitespace():
    assert clean_text(" hello\n  world ") == "hello world"

def test_chunk_text_preserves_source_and_locator():
    chunks = chunk_text("one two three four five", "notes.txt", "page 2", chunk_size=3, overlap=1)
    assert [c.text for c in chunks] == ["one two three", "three four five"]
    assert all(c.source == "notes.txt" and c.locator == "page 2" for c in chunks)

def test_rank_by_keyword_returns_relevant_passage():
    chunks = [Chunk("meeting notes about budget", "a.txt", "page 1"),
              Chunk("python vector database retrieval", "b.md", "section 2")]
    ranked = rank_by_keyword("vector retrieval", chunks)
    assert ranked[0][1].source == "b.md"

def test_citation_has_source_and_locator():
    assert make_citation(Chunk("text", "file.pdf", "page 4"), 1) == "[1] file.pdf, page 4"

def test_invalid_overlap_rejected():
    import pytest
    with pytest.raises(ValueError):
        chunk_text("some text", "a.txt", chunk_size=4, overlap=4)

def test_vector_store_persistence_round_trip(tmp_path):
    import numpy as np
    from rag_engine import LocalVectorStore

    class FakeEncoder:
        def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
            vectors = []
            for text in texts:
                value = float(len(text))
                vectors.append([value, 1.0])
            result = np.asarray(vectors, dtype=np.float32)
            if normalize_embeddings:
                norms = np.linalg.norm(result, axis=1, keepdims=True)
                result = result / norms
            return result

    encoder = FakeEncoder()
    store = LocalVectorStore(encoder=encoder)
    chunks = [Chunk("alpha beta", "notes.txt", "document"), Chunk("gamma delta", "slides.pptx", "slide 2")]
    store.add(chunks)
    saved_path = store.save(tmp_path)

    restored = LocalVectorStore.load(tmp_path, encoder=encoder)
    assert saved_path.exists()
    assert [chunk.source for chunk in restored.chunks] == ["notes.txt", "slides.pptx"]
    assert restored.chunks[1].locator == "slide 2"
    assert np.allclose(restored.vectors, store.vectors)
    assert restored.search("alpha", top_k=1)[0][1].source == "notes.txt"

def test_vector_store_rejects_empty_save(tmp_path):
    from rag_engine import LocalVectorStore

    class FakeEncoder:
        def encode(self, *args, **kwargs):
            raise AssertionError("encoder should not be called")

    store = LocalVectorStore(encoder=FakeEncoder())
    with pytest.raises(ValueError, match="empty knowledge base"):
        store.save(tmp_path)
