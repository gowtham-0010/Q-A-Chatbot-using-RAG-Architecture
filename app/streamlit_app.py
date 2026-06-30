"""
app/streamlit_app.py
=====================
Production-grade Streamlit web application for the RAG Q&A Chatbot.

Features:
  - Upload documents or use pre-built NQ index
  - Ask natural language questions
  - View generated answers with source citations
  - Relevance score visualization
  - Chat history in session
"""

import os
import sys
import logging

import streamlit as st

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from app.utils import (
    setup_logging,
    load_pipeline_cached,
    render_source_card,
    render_relevance_bar,
)

# ── Page Configuration ────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RAG Q&A Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

setup_logging()
logger = logging.getLogger(__name__)

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 700; color: #1a1a2e; }
    .subtitle   { font-size: 1rem; color: #555; margin-bottom: 1.5rem; }
    .answer-box {
        background: #f0f7ff;
        border-left: 4px solid #2563eb;
        padding: 1rem 1.2rem;
        border-radius: 6px;
        font-size: 1rem;
        line-height: 1.6;
        color: #111111 !important;
    }
    .source-card {
        background: #fafafa;
        border: 1px solid #e5e7eb;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.88rem;
    }
    .metric-chip {
        display: inline-block;
        background: #e0f2fe;
        color: #0369a1;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
    }
</style>
""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────────────────────

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/8/8d/42-Idylls_of_the_King_-_project_Gutenberg_etext_1499.jpg/120px-42-Idylls_of_the_King_-_project_Gutenberg_etext_1499.jpg",
             width=60)
    st.markdown("## ⚙️ Settings")

    llm_provider = st.selectbox(
        "LLM Provider",
        ["groq","gemini", "openai", "huggingface"],
        index=0,
        help=(
            "gemini     → Free tier, needs GEMINI_API_KEY (recommended)\n"
            "openai     → Paid, needs OPENAI_API_KEY\n"
            "huggingface → Free, runs fully locally (no API key)"
        ),
    )

    use_reranking = st.toggle("Enable Reranking", value=True,
        help="Cross-encoder reranking improves accuracy but adds latency.")

    top_k = st.slider("Retrieved Chunks (top-k)", 3, 10, 5,
        help="How many chunks to retrieve from the vector store.")

    st.divider()
    st.markdown("### 🗂️ Index Status")

    index_path = "data/processed/faiss_index.bin"
    if os.path.exists(index_path):
        st.success("✅ FAISS Index Ready")
    else:
        st.warning("⚠️ No index found.\nRun: `python scripts/build_index.py`")

    st.divider()
    st.markdown("""
    **About**  
    RAG Chatbot —  
    NLP · AI · Information Retrieval
    """)

# ── Main Layout ───────────────────────────────────────────────────────────────

st.markdown('<p class="main-title">🤖 RAG Q&A Chatbot</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Ask questions — answers are grounded in retrieved documents, not hallucinated.</p>',
    unsafe_allow_html=True,
)

# Load pipeline (cached for performance)
with st.spinner("Loading RAG pipeline..."):
    try:
        pipeline = load_pipeline_cached(
            config_path="configs/config.yaml",
            provider=llm_provider,
            use_reranking=use_reranking,
        )
        st.session_state.pipeline = pipeline
    except Exception as e:
        st.error(f"Failed to load pipeline: {e}")
        st.stop()

# ── Chat Interface ────────────────────────────────────────────────────────────

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("### 💬 Ask a Question")

    with st.form("question_form", clear_on_submit=True):
        question = st.text_input(
            "Your question:",
            placeholder="e.g. Who is the president of France? What is quantum entanglement?",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("🔍 Ask", use_container_width=True)

    if submitted and question.strip():
        with st.spinner("Retrieving context and generating answer..."):
            try:
                result = st.session_state.pipeline.run(question, top_k=top_k)

                # Store in chat history
                st.session_state.chat_history.append({
                    "question": question,
                    "result": result,
                })

            except Exception as e:
                st.error(f"Error: {e}")
                logger.exception("Pipeline error")

    # Display latest answer
    if st.session_state.chat_history:
        latest = st.session_state.chat_history[-1]
        result = latest["result"]

        st.markdown("### 📝 Answer")
        st.markdown(
            f'<div class="answer-box">{result["answer"]}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<span class="metric-chip">⏱ {result["latency_ms"]} ms</span>'
            f'<span class="metric-chip">📚 {len(result["sources"])} sources</span>',
            unsafe_allow_html=True,
        )

        # Sources section
        st.markdown("### 🔍 Retrieved Sources")
        st.caption(result.get("relevance_summary", ""))

        for source in result["sources"]:
            with st.expander(
                f"Source {source['rank']} — Relevance: {source['relevance_pct']}%",
                expanded=(source["rank"] == 1),
            ):
                st.progress(source["relevance_pct"] / 100)
                st.markdown(f"**Matched from question:** _{source['source_question']}_")
                st.markdown(f"**Chunk text:**\n\n{source['text']}")

with col2:
    # Chat History panel
    if len(st.session_state.chat_history) > 1:
        st.markdown("### 📜 Chat History")
        for i, entry in enumerate(reversed(st.session_state.chat_history[:-1]), 1):
            with st.expander(f"Q{len(st.session_state.chat_history) - i}: {entry['question'][:50]}..."):
                st.write(entry["result"]["answer"])

    if st.button("🗑️ Clear History"):
        st.session_state.chat_history = []
        st.rerun()

# ── Example Questions ─────────────────────────────────────────────────────────

st.divider()
st.markdown("### 💡 Try These Example Questions")

examples = [
    "When was the Eiffel Tower built?",
    "Who wrote the Harry Potter series?",
    "What is the speed of light?",
    "What causes the northern lights?",
]

cols = st.columns(len(examples))
for col, ex in zip(cols, examples):
    with col:
        if st.button(ex, use_container_width=True):
            with st.spinner("Generating answer..."):
                try:
                    result = st.session_state.pipeline.run(ex, top_k=top_k)
                    st.session_state.chat_history.append({
                        "question": ex,
                        "result": result,
                    })
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")
