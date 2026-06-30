"""
src/retrieval/chroma_store.py
==============================
Builds and queries a Chroma vector store.

Why Chroma?
  - Persists to disk automatically (no manual save/load needed)
  - Supports metadata filtering (filter by source, date, etc.)
  - Great for development and smaller datasets
  - Easy to inspect and debug collections
"""

import logging
from typing import List, Dict

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


class ChromaStore:
    """
    Chroma-backed vector store for semantic chunk retrieval.

    Usage:
        store = ChromaStore(persist_dir="data/processed/chroma_db")
        store.build(embeddings, chunks)

        # Later (auto-loads from disk):
        store = ChromaStore(persist_dir="data/processed/chroma_db")
        results = store.search(query_embedding, top_k=5)
    """

    def __init__(
        self,
        persist_dir: str = "data/processed/chroma_db",
        collection_name: str = "nq_chunks",
    ):
        """
        Args:
            persist_dir     : Directory where Chroma persists its data
            collection_name : Name of the Chroma collection
        """
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},  # use cosine similarity
        )
        logger.info(
            f"Chroma collection '{collection_name}' "
            f"loaded ({self.collection.count()} existing docs)"
        )

    def build(
        self,
        embeddings,           # np.ndarray shape (N, dim)
        chunks: List[Dict],
        batch_size: int = 500,
    ) -> None:
        """
        Add all chunks and their embeddings to the Chroma collection.
        Operates in batches to avoid memory issues.

        Args:
            embeddings : np.ndarray of shape (N, dim)
            chunks     : Corresponding list of chunk dicts
            batch_size : Number of items to upsert at once
        """
        total = len(chunks)
        logger.info(f"Adding {total} chunks to Chroma...")

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_chunks = chunks[start:end]
            batch_embeddings = embeddings[start:end].tolist()

            self.collection.upsert(
                ids=[str(c["chunk_id"]) for c in batch_chunks],
                embeddings=batch_embeddings,
                documents=[c["text"] for c in batch_chunks],
                metadatas=[
                    {"source_question": c["source_question"]}
                    for c in batch_chunks
                ],
            )
            logger.info(f"  Upserted {end}/{total} chunks...")

        logger.info("Chroma index built and persisted.")

    def search(
        self,
        query_embedding,      # np.ndarray shape (dim,)
        top_k: int = 5,
    ) -> List[Dict]:
        """
        Search for the top-k most similar chunks.

        Args:
            query_embedding : 1D np.ndarray
            top_k           : Number of results to return

        Returns:
            List of dicts with chunk text, metadata, and relevance score
        """
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            output.append({
                "text": doc,
                "source_question": meta.get("source_question", ""),
                "score": float(dist),
                "relevance": 1 - float(dist),  # cosine: distance 0=identical
            })

        return output
