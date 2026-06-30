"""
src/data/loader.py
==================
Loads the NQ-Open dataset from:
  https://github.com/google-research-datasets/natural-questions/tree/master/nq_open

NQ-Open format (what we actually have):
  Each line: {"question": "...", "answer": ["ans1", "ans2", ...]}
  — No HTML, no Wikipedia passages — just Q&A pairs

IMPORTANT: Since NQ-Open has no context/passages, we use Wikipedia via
the `wikipedia` library to fetch context for each question automatically.
This is the correct RAG approach — retrieve context, then answer.

Files to use:
  data/raw/NQ-open.train.jsonl   — 87,925 rows (training + indexing)
  data/raw/NQ-open.dev.jsonl     — 3,610 rows  (evaluation)
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

from tqdm import tqdm

logger = logging.getLogger(__name__)


# ── Original project loader (as given in project doc) ─────────────────────────
# This code was written for the full NQ dataset (with HTML document_text).
# NQ-Open does NOT have document_text, so we use the updated loader below.

def load_nq_dataset_original(file_path: str) -> list:
    """
    Original loader from the project document.
    Only works with the full NQ dataset (has document_text HTML field).
    Kept here for reference.
    """
    import json
    from bs4 import BeautifulSoup

    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            record = json.loads(line)
            html_content = record.get("document_text", "")
            soup = BeautifulSoup(html_content, "html.parser")
            plain_text = soup.get_text(separator=" ", strip=True)
            data.append(plain_text)
    return data


# ── Updated loader for NQ-Open format ────────────────────────────────────────

def load_nq_open(
    file_path: str,
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    """
    Load the NQ-Open dataset (.jsonl format from GitHub).

    NQ-Open record format:
        {"question": "who invented the telephone", "answer": ["Alexander Graham Bell"]}

    Args:
        file_path : Path to NQ-open.train.jsonl or NQ-open.dev.jsonl
        limit     : Max records to load (None = all)

    Returns:
        List of dicts with keys: question, answer (first answer string)
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"\nFile not found: {file_path}\n\n"
            "Download it with:\n"
            "  curl -L https://raw.githubusercontent.com/google-research-datasets/"
            "natural-questions/master/nq_open/NQ-open.train.jsonl "
            "-o data/raw/NQ-open.train.jsonl\n\n"
            "Or on Windows PowerShell:\n"
            "  Invoke-WebRequest -Uri https://raw.githubusercontent.com/"
            "google-research-datasets/natural-questions/master/nq_open/"
            "NQ-open.train.jsonl -OutFile data\\raw\\NQ-open.train.jsonl"
        )

    data = []
    logger.info(f"Loading NQ-Open from: {file_path}")

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(tqdm(f, desc="Loading NQ-Open")):
            if limit and i >= limit:
                break
            try:
                record = json.loads(line.strip())
                question = record.get("question", "").strip()
                answers = record.get("answer", [])

                if not question:
                    continue

                # answer field is a list — take all of them
                answer_str = answers[0] if answers else "No answer available"

                data.append({
                    "question": question,
                    "answer": answer_str,
                    "all_answers": answers,
                })
            except json.JSONDecodeError:
                continue

    logger.info(f"Loaded {len(data)} NQ-Open records.")
    return data


def load_nq_open_with_wikipedia_context(
    file_path: str,
    limit: Optional[int] = 500,
) -> List[Dict[str, str]]:
    """
    Load NQ-Open AND fetch Wikipedia context for each question.

    Since NQ-Open has no passage/context, we use the `wikipedia`
    library to search and retrieve the relevant Wikipedia article
    for each question — which is the proper RAG setup.

    Args:
        file_path : Path to NQ-open .jsonl file
        limit     : Max records (keep low — Wikipedia API has rate limits)

    Returns:
        List of dicts: question, answer, context (Wikipedia text)
    """
    try:
        import wikipedia
    except ImportError:
        raise ImportError("Run: pip install wikipedia-api")

    records = load_nq_open(file_path, limit=limit)
    enriched = []

    logger.info(f"Fetching Wikipedia context for {len(records)} questions...")

    for record in tqdm(records, desc="Fetching Wikipedia"):
        try:
            # Search Wikipedia for the question
            search_results = wikipedia.search(record["question"], results=1)
            if not search_results:
                continue

            # Get the article summary (first ~1000 chars of article)
            page = wikipedia.page(search_results[0], auto_suggest=False)
            context = page.content[:3000]  # First 3000 chars is enough for RAG

            enriched.append({
                "question": record["question"],
                "answer": record["answer"],
                "all_answers": record["all_answers"],
                "context": context,
                "wiki_title": page.title,
            })

        except Exception:
            # Skip if Wikipedia lookup fails (disambiguation, network, etc.)
            continue

    logger.info(f"Enriched {len(enriched)} records with Wikipedia context.")
    return enriched


def load_nq_open_for_rag(
    train_path: str,
    limit: Optional[int] = None,
) -> List[Dict[str, str]]:
    """
    Recommended loader for this RAG project.

    Loads NQ-Open train file and formats records so the RAG pipeline
    treats each answer as the 'context' to embed and index.
    The chatbot can then answer questions by retrieving similar Q&A pairs.

    This is the simplest and most practical approach:
      - Index: question + answer pairs as documents
      - Query: user question → retrieve similar pairs → LLM synthesizes answer

    Args:
        train_path : Path to NQ-open.train.jsonl
        limit      : Number of records to use

    Returns:
        List of dicts: question, answer, context
    """
    records = load_nq_open(train_path, limit=limit)

    formatted = []
    for record in records:
        # Use question + answer as the "context" document to index
        context = (
            f"Question: {record['question']}\n"
            f"Answer: {', '.join(record['all_answers'])}"
        )
        formatted.append({
            "question": record["question"],
            "answer": record["answer"],
            "context": context,
            "all_answers": record["all_answers"],
        })

    return formatted
