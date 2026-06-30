"""
src/explainability/explainer.py
================================
Provides explainability and interpretability for RAG outputs.

Features (as required by project document):
  1. Source citation   — which chunks were used and their relevance scores
  2. Relevance display — normalized 0–100% relevance for each source
  3. Answer grounding  — highlight which source likely contributed the answer
"""

import logging
from typing import List, Dict

logger = logging.getLogger(__name__)


class Explainer:
    """
    Makes RAG outputs interpretable by showing sources and relevance scores.

    Usage:
        explainer   = Explainer()
        explanation = explainer.explain(question, answer, retrieved_chunks)
    """

    def explain(
        self,
        question: str,
        answer: str,
        retrieved_chunks: List[Dict],
    ) -> Dict:
        """
        Build a full explanation of how the answer was generated.

        Args:
            question         : The user's original question
            answer           : The generated answer from the LLM
            retrieved_chunks : Chunks used as context

        Returns:
            Dict with:
              - sources         : list of source info dicts
              - top_source      : the single most relevant source
              - relevance_summary : brief text summary
        """
        sources = self._build_source_citations(retrieved_chunks)
        top_source = sources[0] if sources else None

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "top_source": top_source,
            "relevance_summary": self._summarize_relevance(sources),
        }

    def _build_source_citations(self, chunks: List[Dict]) -> List[Dict]:
        """
        Build a list of source citations with relevance scores.

        Normalizes relevance to 0–100% for display.

        Args:
            chunks : Retrieved chunk dicts

        Returns:
            List of source dicts sorted by relevance (highest first)
        """
        sources = []
        for i, chunk in enumerate(chunks, 1):
            # Prefer rerank_score if available, else use vector relevance
            raw_score = chunk.get("rerank_score", chunk.get("relevance", 0.5))

            # Normalize rerank scores (cross-encoder outputs can be any float)
            # Map to 0-1 via sigmoid-like normalization
            normalized = self._normalize_score(raw_score)

            sources.append({
                "rank": i,
                "text": chunk["text"],
                "source_question": chunk.get("source_question", "N/A"),
                "relevance_score": raw_score,
                "relevance_pct": round(normalized * 100, 1),
            })

        # Sort by relevance score descending
        sources.sort(key=lambda x: x["relevance_score"], reverse=True)

        # Re-assign ranks after sorting
        for i, s in enumerate(sources, 1):
            s["rank"] = i

        return sources

    def _normalize_score(self, score: float) -> float:
        """
        Normalize a raw relevance score to [0, 1].

        Cross-encoder scores can be large positive/negative floats.
        Cosine similarity scores are already in [0, 1].

        Args:
            score : Raw score (any float)

        Returns:
            Float in [0, 1]
        """
        import math
        # Sigmoid normalization — maps any float to (0, 1)
        return 1 / (1 + math.exp(-score))

    def _summarize_relevance(self, sources: List[Dict]) -> str:
        """
        Generate a short human-readable summary of source relevance.

        Args:
            sources : List of source citation dicts

        Returns:
            Summary string
        """
        if not sources:
            return "No sources were retrieved."

        top = sources[0]
        avg_relevance = sum(s["relevance_pct"] for s in sources) / len(sources)

        return (
            f"Retrieved {len(sources)} source(s). "
            f"Top source relevance: {top['relevance_pct']}%. "
            f"Average relevance: {avg_relevance:.1f}%."
        )
