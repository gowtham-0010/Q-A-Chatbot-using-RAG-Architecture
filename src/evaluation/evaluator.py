"""
src/evaluation/evaluator.py
============================
Evaluates the RAG pipeline using NLP metrics.

Metrics:
  1. ROUGE-L     — lightweight, measures answer overlap with ground truth
  2. Relevance % — average relevance of retrieved chunks

NOTE: BERTScore removed — it requires roberta-large (~1.4 GB) which
causes out-of-memory crashes on CPU-only machines with 8 GB RAM.
ROUGE-L is sufficient for this project's evaluation requirements.
"""

import json
import logging
import gc
from typing import List, Dict

import pandas as pd

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Evaluates RAG pipeline quality against ground truth answers.

    Usage:
        evaluator = Evaluator()
        results   = evaluator.evaluate(pipeline, test_samples)
        report    = evaluator.build_leaderboard(results_basic, results_reranked)
    """

    def evaluate(
        self,
        pipeline,
        test_samples: List[Dict],
        sample_size: int = 50,
    ) -> List[Dict]:
        """
        Run the RAG pipeline on test samples and collect metrics.

        Args:
            pipeline     : RAGPipeline instance
            test_samples : List of dicts with "question" and "answer" keys
            sample_size  : How many samples to evaluate

        Returns:
            List of result dicts with predictions and metric scores
        """
        samples = test_samples[:sample_size]
        results = []

        logger.info(f"Evaluating on {len(samples)} samples...")

        for i, sample in enumerate(samples):
            question    = sample["question"]
            ground_truth = sample.get("answer", "")

            try:
                output     = pipeline.run(question)
                prediction = output["answer"]
                sources    = output.get("retrieved_chunks", [])

                rouge_score   = self._compute_rouge(prediction, ground_truth)
                avg_relevance = self._compute_avg_relevance(sources)

                results.append({
                    "question":      question,
                    "ground_truth":  ground_truth,
                    "prediction":    prediction,
                    "rouge_l":       rouge_score,
                    "bert_score":    0.0,          # disabled to save RAM
                    "avg_relevance": avg_relevance,
                })

                if (i + 1) % 10 == 0:
                    logger.info(f"  Evaluated {i + 1}/{len(samples)} samples")
                    gc.collect()   # free memory after every 10 samples

            except Exception as e:
                logger.warning(f"Skipping sample {i} due to error: {e}")
                continue

        gc.collect()
        logger.info(f"Evaluation complete. {len(results)} samples evaluated.")
        return results

    def _compute_rouge(self, prediction: str, reference: str) -> float:
        """
        Compute ROUGE-L F1 score between prediction and reference.

        ROUGE-L measures the longest common subsequence overlap.
        Score range: 0 (no overlap) to 1 (perfect match).
        Very lightweight — no large model download required.
        """
        try:
            from rouge_score import rouge_scorer
            scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
            score  = scorer.score(reference, prediction)
            return round(score["rougeL"].fmeasure, 4)
        except ImportError:
            logger.warning("rouge_score not installed. Run: pip install rouge-score")
            return 0.0
        except Exception:
            return 0.0

    def _compute_avg_relevance(self, chunks: List[Dict]) -> float:
        """
        Compute average relevance score of retrieved chunks.

        Args:
            chunks : List of chunk dicts with "relevance" key

        Returns:
            Average relevance in [0, 1]
        """
        if not chunks:
            return 0.0
        scores = [c.get("relevance", 0) for c in chunks]
        return round(sum(scores) / len(scores), 4)

    def compute_summary(self, results: List[Dict]) -> Dict:
        """
        Summarize evaluation results into aggregate metrics.

        Args:
            results : List of per-sample result dicts

        Returns:
            Summary dict with mean metrics
        """
        if not results:
            return {}

        df = pd.DataFrame(results)
        return {
            "num_samples":            len(results),
            "avg_rouge_l":            round(df["rouge_l"].mean(), 4),
            "avg_relevance":          round(df["avg_relevance"].mean(), 4),
            "response_relevance_pct": round(df["avg_relevance"].mean() * 100, 1),
        }

    def build_leaderboard(
        self,
        basic_results:    List[Dict],
        reranked_results: List[Dict],
        save_path: str = "data/processed/eval_results.json",
    ) -> pd.DataFrame:
        """
        Build a model leaderboard comparing basic vs reranked RAG.

        Args:
            basic_results    : Results from RAG without reranking
            reranked_results : Results from RAG with reranking
            save_path        : Where to save the JSON results

        Returns:
            pandas DataFrame showing the leaderboard
        """
        basic_summary    = self.compute_summary(basic_results)
        reranked_summary = self.compute_summary(reranked_results)

        leaderboard = pd.DataFrame([
            {"Model": "Basic RAG (no reranking)",    **basic_summary},
            {"Model": "Advanced RAG (with reranking)", **reranked_summary},
        ])

        all_results = {
            "basic_rag":    basic_summary,
            "advanced_rag": reranked_summary,
        }

        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(all_results, f, indent=2)

        logger.info(f"Leaderboard saved to: {save_path}")
        return leaderboard

    def save_results(self, results: List[Dict], path: str) -> None:
        """Save per-sample results to JSON for later analysis."""
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to: {path}")
