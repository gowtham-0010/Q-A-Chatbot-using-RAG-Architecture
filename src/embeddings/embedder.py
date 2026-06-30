"""
src/embeddings/embedder.py
===========================
Generates dense vector embeddings for text chunks using Sentence Transformers.

Model: all-MiniLM-L6-v2
  - 384-dimensional embeddings
  - Very fast inference on CPU
  - Strong semantic similarity performance
  - Ideal for RAG retrieval tasks
"""

import logging
import pickle
from pathlib import Path
from typing import List, Dict

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

logger = logging.getLogger(__name__)


class Embedder:
    """
    Wraps a SentenceTransformer model to embed text chunks in batches.

    Usage:
        embedder = Embedder(model_name="all-MiniLM-L6-v2")
        vectors  = embedder.embed_chunks(chunks)
        embedder.save(vectors, chunks, "data/processed/embeddings.pkl")
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        """
        Args:
            model_name : HuggingFace model identifier
            device     : "cpu" or "cuda"
        """
        logger.info(f"Loading embedding model: {model_name} on {device}")
        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)

    def embed_text(self, text: str) -> np.ndarray:
        """
        Embed a single string.

        Args:
            text : Input string

        Returns:
            1D numpy array of shape (embedding_dim,)
        """
        return self.model.encode(text, convert_to_numpy=True)

    def embed_chunks(
        self,
        chunks: List[Dict],
        batch_size: int = 64,
    ) -> np.ndarray:
        """
        Embed all chunks in batches.

        Args:
            chunks     : List of chunk dicts (must have "text" key)
            batch_size : Number of texts per batch

        Returns:
            2D numpy array of shape (num_chunks, embedding_dim)
        """
        texts = [chunk["text"] for chunk in chunks]
        logger.info(f"Embedding {len(texts)} chunks with batch_size={batch_size}...")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )

        logger.info(f"Embeddings shape: {embeddings.shape}")
        return embeddings

    def save(
        self,
        embeddings: np.ndarray,
        chunks: List[Dict],
        save_path: str,
    ) -> None:
        """
        Save embeddings and their corresponding chunks to disk.

        Args:
            embeddings : numpy array of shape (N, dim)
            chunks     : List of chunk dicts
            save_path  : File path to save the .pkl file
        """
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        payload = {"embeddings": embeddings, "chunks": chunks}
        with open(save_path, "wb") as f:
            pickle.dump(payload, f)
        logger.info(f"Saved embeddings to: {save_path}")

    @staticmethod
    def load(load_path: str) -> Dict:
        """
        Load previously saved embeddings and chunks from disk.

        Args:
            load_path : Path to the .pkl file

        Returns:
            Dict with keys "embeddings" (np.ndarray) and "chunks" (list)
        """
        with open(load_path, "rb") as f:
            payload = pickle.load(f)
        logger.info(f"Loaded embeddings from: {load_path}")
        return payload
