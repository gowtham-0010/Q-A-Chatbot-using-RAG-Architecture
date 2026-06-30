"""
src/data/preprocessor.py
=========================
Handles all text cleaning and document chunking.

Steps:
  1. Clean raw text (remove URLs, extra whitespace, special chars)
  2. Split long documents into overlapping semantic chunks
     so the embedder and retriever work on manageable pieces
"""

import re
import logging
from typing import List, Dict

import nltk
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Download NLTK punkt tokenizer if not already present
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

logger = logging.getLogger(__name__)


# ── Text Cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Clean raw text by removing noise common in Wikipedia HTML extracts.

    Removes:
        - URLs
        - HTML entity remnants (e.g., &amp;)
        - Multiple whitespace / newlines
        - Leading and trailing whitespace

    Args:
        text : Raw input string

    Returns:
        Cleaned string
    """
    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove HTML entities
    text = re.sub(r"&[a-z]+;", " ", text)

    # Remove non-ASCII characters
    text = re.sub(r"[^\x00-\x7F]+", " ", text)

    # Collapse multiple spaces/newlines into a single space
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ── Document Chunking ─────────────────────────────────────────────────────────

def chunk_documents(
    data: List[Dict[str, str]],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> List[Dict[str, str]]:
    """
    Split each document's context into smaller overlapping chunks.

    Why chunking?
      Embedding models have token limits. Long Wikipedia passages must
      be split so each chunk can be independently embedded and retrieved.
      Overlap ensures context is not lost at chunk boundaries.

    Args:
        data         : List of dicts with keys: question, context, answer
        chunk_size   : Max characters per chunk
        chunk_overlap: Characters of overlap between consecutive chunks

    Returns:
        List of chunk dicts with keys: text, source_question, chunk_id
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],  # prefer sentence boundaries
    )

    all_chunks = []
    chunk_id = 0

    for record in data:
        cleaned = clean_text(record["context"])

        if len(cleaned) < 50:  # skip near-empty documents
            continue

        splits = splitter.split_text(cleaned)

        for split in splits:
            if len(split.strip()) < 30:  # skip tiny fragments
                continue
            all_chunks.append({
                "chunk_id": chunk_id,
                "text": split.strip(),
                "source_question": record["question"],
                "ground_truth_answer": record.get("answer", ""),
            })
            chunk_id += 1

    logger.info(f"Created {len(all_chunks)} chunks from {len(data)} documents.")
    return all_chunks
