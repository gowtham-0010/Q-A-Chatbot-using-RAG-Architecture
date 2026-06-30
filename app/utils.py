"""
app/utils.py
=============
Helper functions for the Streamlit app.
Includes pipeline caching (important — prevents re-loading on every interaction).
"""

import logging
import os
import sys

import streamlit as st
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def setup_logging(level: str = "INFO") -> None:
    """Configure logging for the app."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[
            logging.StreamHandler(),
        ],
    )


@st.cache_resource(show_spinner=False)
def load_pipeline_cached(
    config_path: str,
    provider: str = "openai",
    use_reranking: bool = True,
):
    """
    Load and cache the RAG pipeline.

    @st.cache_resource ensures this only runs ONCE per Streamlit session,
    even if the user interacts with the app repeatedly.

    Args:
        config_path    : Path to config.yaml
        provider       : LLM provider ("openai" or "huggingface")
        use_reranking  : Whether to use cross-encoder reranking

    Returns:
        Initialized RAGPipeline instance
    """
    from src.pipeline import RAGPipeline

    # Temporarily patch config with runtime settings
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    cfg["generation"]["provider"] = provider
    cfg["retrieval"]["use_reranking"] = use_reranking

    # Write patched config to a temp file for from_config()
    temp_config = config_path.replace(".yaml", "_runtime.yaml")
    with open(temp_config, "w") as f:
        yaml.dump(cfg, f)

    pipeline = RAGPipeline.from_config(temp_config)
    return pipeline


def render_source_card(source: dict) -> str:
    """
    Build an HTML source card for display in Streamlit.

    Args:
        source : Source dict with text, relevance_pct, source_question

    Returns:
        HTML string
    """
    relevance = source.get("relevance_pct", 0)
    bar_color = "#22c55e" if relevance > 70 else "#f59e0b" if relevance > 40 else "#ef4444"

    return f"""
    <div class="source-card">
        <b>Source {source['rank']}</b> &nbsp;
        <span style="color:{bar_color};font-weight:600">{relevance}% relevant</span>
        <br/><br/>
        <i>Matched from: {source.get('source_question', 'N/A')}</i>
        <br/><br/>
        {source['text'][:300]}...
    </div>
    """


def render_relevance_bar(relevance_pct: float) -> str:
    """
    Build a simple HTML relevance bar.

    Args:
        relevance_pct : Relevance percentage (0–100)

    Returns:
        HTML string
    """
    color = "#22c55e" if relevance_pct > 70 else "#f59e0b" if relevance_pct > 40 else "#ef4444"
    return f"""
    <div style="background:#e5e7eb;border-radius:4px;height:8px;width:100%;margin:4px 0">
        <div style="background:{color};width:{relevance_pct}%;height:8px;border-radius:4px"></div>
    </div>
    """
