"""
tests/test_pipeline.py
=======================
Unit tests for the core RAG pipeline components.
Run with: pytest tests/ -v
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch


# ── Data Tests ────────────────────────────────────────────────────────────────

class TestPreprocessor:
    """Tests for text cleaning and chunking."""

    def test_clean_text_removes_urls(self):
        from src.data.preprocessor import clean_text
        text = "Visit https://example.com for more info"
        result = clean_text(text)
        assert "http" not in result
        assert "example.com" not in result

    def test_clean_text_collapses_whitespace(self):
        from src.data.preprocessor import clean_text
        text = "hello    world\n\n\ntest"
        result = clean_text(text)
        assert "  " not in result

    def test_chunk_documents_splits_long_text(self):
        from src.data.preprocessor import chunk_documents
        data = [{
            "question": "test question",
            "context": "word " * 300,  # Very long text
            "answer": "test answer",
        }]
        chunks = chunk_documents(data, chunk_size=200, chunk_overlap=20)
        assert len(chunks) > 1  # Should produce multiple chunks

    def test_chunk_documents_preserves_source(self):
        from src.data.preprocessor import chunk_documents
        data = [{
            "question": "what is AI?",
            "context": "Artificial intelligence is the simulation " * 20,
            "answer": "AI is the simulation of human intelligence",
        }]
        chunks = chunk_documents(data, chunk_size=200, chunk_overlap=20)
        assert all(c["source_question"] == "what is AI?" for c in chunks)


# ── Embedder Tests ────────────────────────────────────────────────────────────

class TestEmbedder:
    """Tests for the Embedder class."""

    def test_embed_text_returns_array(self):
        from src.embeddings.embedder import Embedder
        embedder = Embedder(model_name="all-MiniLM-L6-v2")
        vec = embedder.embed_text("hello world")
        assert isinstance(vec, np.ndarray)
        assert vec.ndim == 1
        assert vec.shape[0] == 384  # MiniLM-L6-v2 output dim

    def test_embed_chunks_returns_correct_shape(self):
        from src.embeddings.embedder import Embedder
        embedder = Embedder()
        chunks = [
            {"text": "The sky is blue"},
            {"text": "Water is H2O"},
            {"text": "Python is a programming language"},
        ]
        embeddings = embedder.embed_chunks(chunks, batch_size=2)
        assert embeddings.shape == (3, 384)

    def test_embed_save_load(self, tmp_path):
        from src.embeddings.embedder import Embedder
        embedder = Embedder()
        chunks = [{"text": "test chunk"}]
        embeddings = embedder.embed_chunks(chunks)
        save_path = str(tmp_path / "embeddings.pkl")
        embedder.save(embeddings, chunks, save_path)
        loaded = Embedder.load(save_path)
        assert "embeddings" in loaded
        assert "chunks" in loaded
        np.testing.assert_array_equal(loaded["embeddings"], embeddings)


# ── FAISS Store Tests ─────────────────────────────────────────────────────────

class TestFAISSStore:
    """Tests for FAISS vector store."""

    def test_build_and_search(self):
        from src.retrieval.faiss_store import FAISSStore
        store = FAISSStore()
        embeddings = np.random.rand(10, 384).astype("float32")
        chunks = [{"chunk_id": i, "text": f"chunk {i}", "source_question": "q"} for i in range(10)]
        store.build(embeddings, chunks)

        query = np.random.rand(384).astype("float32")
        results = store.search(query, top_k=3)
        assert len(results) == 3
        assert all("text" in r for r in results)
        assert all("relevance" in r for r in results)

    def test_save_and_load(self, tmp_path):
        from src.retrieval.faiss_store import FAISSStore
        store = FAISSStore()
        embeddings = np.random.rand(5, 384).astype("float32")
        chunks = [{"chunk_id": i, "text": f"chunk {i}", "source_question": "q"} for i in range(5)]
        store.build(embeddings, chunks)

        index_path = str(tmp_path / "test.bin")
        store.save(index_path)

        loaded_store = FAISSStore.load(index_path)
        assert loaded_store.index.ntotal == 5


# ── Generator Tests ───────────────────────────────────────────────────────────

class TestGenerator:
    """Tests for the Generator class."""

    def test_build_context(self):
        from src.generation.generator import Generator
        gen = MagicMock(spec=Generator)
        gen._build_context = Generator._build_context.__get__(gen)

        chunks = [
            {"text": "Paris is the capital of France."},
            {"text": "France is in Western Europe."},
        ]
        context = gen._build_context(chunks)
        assert "[Source 1]" in context
        assert "[Source 2]" in context
        assert "Paris is the capital" in context

    @patch("src.generation.generator.os.getenv", return_value="fake-key")
    def test_generator_init_openai(self, mock_env):
        """Test that Generator initializes without crashing."""
        with patch("src.generation.generator.OpenAI"):
            from src.generation.generator import Generator
            gen = Generator(provider="openai")
            assert gen.provider == "openai"


# ── Explainer Tests ───────────────────────────────────────────────────────────

class TestExplainer:
    """Tests for the Explainer class."""

    def test_explain_returns_correct_keys(self):
        from src.explainability.explainer import Explainer
        explainer = Explainer()
        chunks = [
            {"text": "The Eiffel Tower is in Paris.", "source_question": "Where is Eiffel Tower?", "relevance": 0.9},
            {"text": "Paris is in France.", "source_question": "Where is Paris?", "relevance": 0.7},
        ]
        result = explainer.explain("Where is the Eiffel Tower?", "The Eiffel Tower is in Paris.", chunks)
        assert "sources" in result
        assert "top_source" in result
        assert "relevance_summary" in result
        assert len(result["sources"]) == 2

    def test_relevance_pct_in_range(self):
        from src.explainability.explainer import Explainer
        explainer = Explainer()
        chunks = [{"text": "test", "source_question": "q", "relevance": 0.8}]
        result = explainer.explain("q", "a", chunks)
        for source in result["sources"]:
            assert 0 <= source["relevance_pct"] <= 100
