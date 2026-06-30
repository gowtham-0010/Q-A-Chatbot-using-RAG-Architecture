"""
src/pipeline.py
================
The main RAG pipeline — ties together all components end-to-end.

Flow:
  User Query
      │
      ▼
  [Embedder]  → query embedding
      │
      ▼
  [Vector Store] → top-k candidate chunks
      │
      ▼
  [Reranker] (optional) → reranked top chunks
      │
      ▼
  [Generator] → LLM answer with context
      │
      ▼
  [Explainer] → sources + relevance scores
      │
      ▼
  Final Output: { answer, sources, relevance, prompt }
"""

import logging
import time
from typing import Dict, List, Optional

import yaml

from src.data.loader import load_nq_open_for_rag
from src.data.preprocessor import chunk_documents
from src.embeddings.embedder import Embedder
from src.retrieval.faiss_store import FAISSStore
from src.retrieval.chroma_store import ChromaStore
from src.retrieval.retriever import Retriever
from src.generation.generator import Generator
from src.explainability.explainer import Explainer

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    End-to-end Retrieval-Augmented Generation pipeline.

    Supports:
      - FAISS or Chroma vector stores
      - Groq (free), OpenAI, or HuggingFace LLMs
      - Optional cross-encoder reranking
      - Source citations and relevance scores

    Usage:
        pipeline = RAGPipeline.from_config("configs/config.yaml")
        pipeline.build_index(data_path="data/raw/NQ-open.train.jsonl", limit=5000)

        result = pipeline.run("Who wrote Hamlet?")
        print(result["answer"])
        print(result["sources"])
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store,
        retriever: Retriever,
        generator: Generator,
        explainer: Explainer,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.retriever = retriever
        self.generator = generator
        self.explainer = explainer

    @classmethod
    def from_config(cls, config_path: str = "configs/config.yaml") -> "RAGPipeline":
        """
        Build the full pipeline from a YAML config file.

        Args:
            config_path : Path to config.yaml

        Returns:
            Initialized RAGPipeline instance
        """
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

        # 1. Embedder
        emb_cfg = cfg["embeddings"]
        embedder = Embedder(
            model_name=emb_cfg["model_name"],
            device=emb_cfg["device"],
        )

        # 2. Vector Store
        vs_cfg = cfg["vector_store"]
        backend = vs_cfg["backend"]

        if backend == "faiss":
            import os
            index_path = vs_cfg["faiss_index_path"]
            if os.path.exists(index_path):
                logger.info("Loading existing FAISS index...")
                vector_store = FAISSStore.load(index_path)
            else:
                logger.info("No existing FAISS index. Call build_index() first.")
                vector_store = FAISSStore()
        elif backend == "chroma":
            vector_store = ChromaStore(
                persist_dir=vs_cfg["chroma_persist_dir"],
                collection_name=vs_cfg["collection_name"],
            )
        else:
            raise ValueError(f"Unknown vector store backend: {backend}")

        # 3. Retriever
        ret_cfg = cfg["retrieval"]
        retriever = Retriever(
            vector_store=vector_store,
            embedder=embedder,
            use_reranking=ret_cfg["use_reranking"],
            reranker_model=ret_cfg["reranker_model"],
            rerank_top_k=ret_cfg["rerank_top_k"],
        )

        # 4. Generator — groq, openai, or huggingface only
        gen_cfg = cfg["generation"]
        generator = Generator(
            provider=gen_cfg["provider"],
            groq_model=gen_cfg.get("groq_model", "llama3-8b-8192"),
            openai_model=gen_cfg.get("openai_model", "gpt-3.5-turbo"),
            huggingface_model=gen_cfg.get("huggingface_model", "google/flan-t5-base"),
            max_tokens=gen_cfg["max_tokens"],
            temperature=gen_cfg["temperature"],
        )

        # 5. Explainer
        explainer = Explainer()

        return cls(
            embedder=embedder,
            vector_store=vector_store,
            retriever=retriever,
            generator=generator,
            explainer=explainer,
        )

    def build_index(
        self,
        data_path: str,
        limit: Optional[int] = 5000,
        config_path: str = "configs/config.yaml",
    ) -> None:
        """
        Load the NQ-Open dataset, chunk it, embed it, and build the vector index.
        Run this ONCE before using the pipeline for queries.

        Args:
            data_path   : Path to NQ-open.train.jsonl
            limit       : Number of records to use (None = full dataset)
            config_path : Config file for save paths
        """
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)

        # Step 1: Load NQ-Open data
        logger.info("Step 1/4: Loading NQ-Open dataset...")
        data = load_nq_open_for_rag(data_path, limit=limit)

        # Step 2: Chunk documents
        logger.info("Step 2/4: Chunking documents...")
        chunks = chunk_documents(
            data,
            chunk_size=cfg["data"]["chunk_size"],
            chunk_overlap=cfg["data"]["chunk_overlap"],
        )

        # Step 3: Embed chunks
        logger.info("Step 3/4: Embedding chunks...")
        embeddings = self.embedder.embed_chunks(
            chunks, batch_size=cfg["embeddings"]["batch_size"]
        )

        # Save embeddings cache
        cache_path = cfg["embeddings"]["cache_path"]
        self.embedder.save(embeddings, chunks, cache_path)

        # Step 4: Build vector index
        logger.info("Step 4/4: Building vector index...")
        self.vector_store.build(embeddings, chunks)

        # Save FAISS index to disk
        vs_cfg = cfg["vector_store"]
        if vs_cfg["backend"] == "faiss":
            self.vector_store.save(vs_cfg["faiss_index_path"])

        logger.info("Index built successfully. Pipeline is ready.")

    def run(self, question: str, top_k: int = 5) -> Dict:
        """
        Run the full RAG pipeline for a user question.

        Args:
            question : User's natural language question
            top_k    : Number of chunks to retrieve from vector store

        Returns:
            Dict with:
              - answer            : Generated answer string
              - retrieved_chunks  : List of source chunks with scores
              - sources           : Formatted source citations
              - relevance_summary : Text summary of source relevance
              - latency_ms        : End-to-end latency in milliseconds
        """
        start_time = time.time()

        # Stage 1: Retrieve
        retrieved_chunks = self.retriever.retrieve(question, top_k=top_k)

        if not retrieved_chunks:
            return {
                "answer": "I could not find relevant information to answer your question.",
                "retrieved_chunks": [],
                "sources": [],
                "relevance_summary": "No sources retrieved.",
                "latency_ms": 0,
            }

        # Stage 2: Generate
        gen_output = self.generator.generate(question, retrieved_chunks)

        # Stage 3: Explain
        explanation = self.explainer.explain(
            question=question,
            answer=gen_output["answer"],
            retrieved_chunks=retrieved_chunks,
        )

        latency_ms = round((time.time() - start_time) * 1000, 1)

        return {
            "answer": gen_output["answer"],
            "retrieved_chunks": retrieved_chunks,
            "sources": explanation["sources"],
            "relevance_summary": explanation["relevance_summary"],
            "prompt": gen_output["prompt"],
            "latency_ms": latency_ms,
        }