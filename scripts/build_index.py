"""
scripts/build_index.py
=======================
One-time script to build the FAISS vector index from NQ-Open dataset.

Run this BEFORE starting the web app.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --limit 5000
    python scripts/build_index.py --train_path data/raw/NQ-open.train.jsonl --limit 10000
"""

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from src.data.loader import load_nq_open_for_rag
from src.data.preprocessor import chunk_documents
from src.embeddings.embedder import Embedder
from src.retrieval.faiss_store import FAISSStore
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Build RAG vector index from NQ-Open dataset")
    parser.add_argument(
        "--train_path",
        type=str,
        default="data/raw/NQ-open.train.jsonl",
        help="Path to NQ-open.train.jsonl",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5000,
        help="Number of records to use (default: 5000). Use 0 for all 87,925.",
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    limit = args.limit if args.limit > 0 else None

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    logger.info("=" * 60)
    logger.info("Building RAG Index from NQ-Open")
    logger.info(f"  File    : {args.train_path}")
    logger.info(f"  Records : {limit or 'All 87,925'}")
    logger.info("=" * 60)

    # Step 1: Load NQ-Open
    logger.info("\nStep 1/4: Loading NQ-Open dataset...")
    data = load_nq_open_for_rag(args.train_path, limit=limit)
    logger.info(f"Loaded {len(data)} records.")

    # Step 2: Chunk documents
    logger.info("\nStep 2/4: Chunking documents...")
    chunks = chunk_documents(
        data,
        chunk_size=cfg["data"]["chunk_size"],
        chunk_overlap=cfg["data"]["chunk_overlap"],
    )
    logger.info(f"Created {len(chunks)} chunks.")

    # Step 3: Embed
    logger.info("\nStep 3/4: Embedding chunks...")
    os.makedirs("data/processed", exist_ok=True)
    embedder = Embedder(
        model_name=cfg["embeddings"]["model_name"],
        device=cfg["embeddings"]["device"],
    )
    embeddings = embedder.embed_chunks(chunks, batch_size=cfg["embeddings"]["batch_size"])
    embedder.save(embeddings, chunks, cfg["embeddings"]["cache_path"])

    # Step 4: Build FAISS index
    logger.info("\nStep 4/4: Building FAISS index...")
    store = FAISSStore()
    store.build(embeddings, chunks)
    store.save(cfg["vector_store"]["faiss_index_path"])

    logger.info("\n" + "=" * 60)
    logger.info("SUCCESS! Index is ready.")
    logger.info("Run: streamlit run app/streamlit_app.py")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
