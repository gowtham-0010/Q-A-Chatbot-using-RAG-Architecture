"""
src/retrieval/faiss_store.py
=============================
Builds and queries a FAISS (Facebook AI Similarity Search) index.

Why FAISS?
  - Extremely fast approximate nearest-neighbor search
  - Works entirely in memory (or memory-mapped for large datasets)
  - Best choice when the dataset fits in RAM and speed is critical
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict, Tuple

import faiss
import numpy as np

logger = logging.getLogger(__name__)


class FAISSStore:
    """
    FAISS-backed vector store for semantic chunk retrieval.

    Usage:
        store = FAISSStore()
        store.build(embeddings, chunks)
        store.save("data/processed/faiss_index.bin")

        # Later:
        store = FAISSStore.load("data/processed/faiss_index.bin")
        results = store.search(query_embedding, top_k=5)
    """

    def __init__(self):
        self.index = None
        self.chunks: List[Dict] = []

    def build(self, embeddings: np.ndarray, chunks: List[Dict]) -> None:
        """
        Build a flat L2 FAISS index from embeddings.

        Args:
            embeddings : np.ndarray of shape (N, dim)
            chunks     : Corresponding list of chunk dicts
        """
        embeddings = embeddings.astype("float32")
        dim = embeddings.shape[1]

        # IndexFlatL2 = exact search, brute force
        # Use IndexIVFFlat for large datasets (>100k chunks) for speed
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)
        self.chunks = chunks

        logger.info(
            f"FAISS index built: {self.index.ntotal} vectors, dim={dim}"
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[Dict]:
        """
        Search for the top-k most similar chunks to a query embedding.

        Args:
            query_embedding : 1D np.ndarray of shape (dim,)
            top_k           : Number of results to return

        Returns:
            List of dicts: each chunk dict plus a "score" (L2 distance, lower = better)
        """
        if self.index is None:
            raise RuntimeError("FAISS index not built. Call build() first.")

        query = query_embedding.astype("float32").reshape(1, -1)
        distances, indices = self.index.search(query, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for unfilled slots
                continue
            chunk = self.chunks[idx].copy()
            chunk["score"] = float(dist)       # L2 distance (lower = better)
            chunk["relevance"] = 1 / (1 + float(dist))  # Convert to 0-1 relevance
            results.append(chunk)

        return results

    def save(self, index_path: str) -> None:
        """
        Save the FAISS index and chunks to disk.

        Args:
            index_path : Path to save the .bin file
        """
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, index_path)

        chunks_path = index_path.replace(".bin", "_chunks.pkl")
        with open(chunks_path, "wb") as f:
            pickle.dump(self.chunks, f)

        logger.info(f"FAISS index saved to: {index_path}")

    @classmethod
    def load(cls, index_path: str) -> "FAISSStore":
        """
        Load a previously saved FAISS index and its chunks.

        Args:
            index_path : Path to the .bin file

        Returns:
            FAISSStore instance ready for search
        """
        store = cls()
        store.index = faiss.read_index(index_path)

        chunks_path = index_path.replace(".bin", "_chunks.pkl")
        with open(chunks_path, "rb") as f:
            store.chunks = pickle.load(f)

        logger.info(
            f"FAISS index loaded: {store.index.ntotal} vectors"
        )
        return store
