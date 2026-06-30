"""
scripts/evaluate_pipeline.py
=============================
Runs evaluation comparing Basic RAG vs Advanced RAG (with reranking).
Outputs a model leaderboard and saves full results to JSON.

Usage:
    python scripts/evaluate_pipeline.py --sample_size 200
"""

import argparse
import logging
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from src.data.loader import load_nq_dataset
from src.pipeline import RAGPipeline
from src.evaluation.evaluator import Evaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RAG pipeline")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--sample_size", type=int, default=200)
    return parser.parse_args()


def main():
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Load test samples from NQ
    logger.info("Loading test samples...")
    test_data = load_nq_dataset(cfg["data"]["raw_path"], limit=500)
    test_samples = test_data[:args.sample_size]

    evaluator = Evaluator()

    # ── Evaluate Basic RAG (no reranking) ──────────────────────────────────
    logger.info("\nEvaluating BASIC RAG (no reranking)...")
    basic_pipeline = RAGPipeline.from_config(args.config)
    basic_pipeline.retriever.use_reranking = False

    basic_results = evaluator.evaluate(basic_pipeline, test_samples, args.sample_size)
    basic_summary = evaluator.compute_summary(basic_results)

    # ── Evaluate Advanced RAG (with reranking) ─────────────────────────────
    logger.info("\nEvaluating ADVANCED RAG (with reranking)...")
    advanced_pipeline = RAGPipeline.from_config(args.config)
    advanced_pipeline.retriever.use_reranking = True

    advanced_results = evaluator.evaluate(advanced_pipeline, test_samples, args.sample_size)
    advanced_summary = evaluator.compute_summary(advanced_results)

    # ── Build Leaderboard ──────────────────────────────────────────────────
    leaderboard = evaluator.build_leaderboard(
        basic_results,
        advanced_results,
        save_path=cfg["evaluation"]["results_path"],
    )

    # ── Print Results ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("MODEL LEADERBOARD")
    print("=" * 60)
    print(leaderboard.to_string(index=False))
    print("=" * 60)

    print("\nBASIC RAG Summary:")
    for k, v in basic_summary.items():
        print(f"  {k}: {v}")

    print("\nADVANCED RAG Summary:")
    for k, v in advanced_summary.items():
        print(f"  {k}: {v}")

    print(f"\nDetailed results saved to: {cfg['evaluation']['results_path']}")


if __name__ == "__main__":
    main()
