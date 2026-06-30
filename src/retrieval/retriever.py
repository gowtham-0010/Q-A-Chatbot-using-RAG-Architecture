"""
src/retrieval/retriever.py
===========================
Handles semantic retrieval with optional cross-encoder reranking.

Two-stage retrieval pipeline:
  Stage 1 — Bi-encoder (fast): query → embedding → FAISS/Chroma top-k
  Stage 2 — Cross-encoder (accurate): rerank top-k by full query-chunk relevance

Why reranking?
  Bi-encoders encode query and chunks independently (fast but approximate).
  Cross-encoders jointly score (query, chunk) pairs — much more accurate
  but too slow to run on the full corpus. Running it only on top-k results
  gives the best of both worlds.
"""

import logging
from typing import List, Dict, Union

import numpy as np
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class Retriever:
    """
    Two-stage retriever: semantic search + cross-encoder reranking.

    Usage:
        retriever = Retriever(vector_store, embedder, use_reranking=True)
        results   = retriever.retrieve("Who wrote Hamlet?", top_k=5)
    """

    def __init__(
        self,
        vector_store,         # FAISSStore or ChromaStore instance
        embedder,             # Embedder instance
        use_reranking: bool = True,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        rerank_top_k: int = 3,
    ):
        """
        Args:
            vector_store   : Initialized FAISSStore or ChromaStore
            embedder       : Initialized Embedder
            use_reranking  : Whether to apply cross-encoder reranking
            reranker_model : HuggingFace cross-encoder model name
            rerank_top_k   : Final number of chunks after reranking
        """
        self.vector_store = vector_store
        self.embedder = embedder
        self.use_reranking = use_reranking
        self.rerank_top_k = rerank_top_k

        if use_reranking:
            logger.info(f"Loading cross-encoder reranker: {reranker_model}")
            self.reranker = CrossEncoder(reranker_model)
        else:
            self.reranker = None

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Retrieve the most relevant chunks for a user query.

        Pipeline:
          1. Embed the query
          2. Retrieve top_k candidates from vector store
          3. (Optional) Rerank with cross-encoder and return rerank_top_k

        Args:
            query  : User's natural language question
            top_k  : Number of candidates from vector store

        Returns:
            List of chunk dicts sorted by relevance (most relevant first)
        """
        # Stage 1: Semantic search
        query_embedding = self.embedder.embed_text(query)
        candidates = self.vector_store.search(query_embedding, top_k=top_k)

        if not candidates:
            logger.warning("No candidates retrieved from vector store.")
            return []

        # Stage 2: Optional reranking
        if self.use_reranking and self.reranker:
            candidates = self._rerank(query, candidates)

        return candidates

    def _rerank(self, query: str, candidates: List[Dict]) -> List[Dict]:
        """
        Rerank candidates using a cross-encoder for higher accuracy.

        Args:
            query      : Original user query
            candidates : List of chunk dicts from Stage 1

        Returns:
            Top rerank_top_k chunks sorted by cross-encoder score
        """
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.reranker.predict(pairs)

        # Attach reranking score to each candidate
        for chunk, score in zip(candidates, scores):
            chunk["rerank_score"] = float(score)

        # Sort by rerank score (higher = more relevant)
        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)

        logger.info(
            f"Reranked {len(candidates)} candidates → returning top {self.rerank_top_k}"
        )
        return reranked[: self.rerank_top_k]
