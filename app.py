"""Streamlit UI for Chinese Criminal Law Q&A Agent.

Usage:
    streamlit run app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import warnings
warnings.filterwarnings("ignore")

# Import core components at module level to avoid Streamlit cache staleness
from legal_agent.config import settings, resolve_path
from legal_agent.embeddings.embedding_factory import create_embeddings
from legal_agent.vectorstore.store_manager import VectorStoreManager
from legal_agent.vectorstore.bm25_index import BM25Index
from legal_agent.agent.tools import init_tools
from legal_agent.agent.graph import build_agent_graph
from langchain_deepseek import ChatDeepSeek

# ── Page config ──

st.set_page_config(
    page_title="中国刑法问答助手",
    page_icon="⚖️",
    layout="wide",
)

# ── Design System: "Legal Ink" ─────────────────────────────
# Inspired by traditional Chinese legal documents:
# ink on rice paper, vermillion official seals.
# Palette: Ink Black, Slate, Vermillion, Rice Paper, Aged Ink, Border Grey

st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@400;600;700&display=swap');

/* ── Root Tokens ── */
:root {
    --ink-black:    #14181f;
    --slate:        #1c212a;
    --slate-hover:  #242b36;
    --vermillion:   #c43a31;
    --vermillion-dim: rgba(196, 58, 49, 0.15);
    --rice-paper:   #e3d9c8;
    --aged-ink:     #8b8579;
    --border:       #2a3240;
    --radius:       6px;
}

/* ── Page Background ── */
.stApp {
    background: var(--ink-black);
}

/* ── Main container ── */
.main .block-container {
    max-width: 780px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* ── Header: The Signature Moment ── */
.app-header {
    text-align: center;
    padding: 2rem 0 1.5rem 0;
    margin-bottom: 1.5rem;
}
.app-header h1 {
    font-family: 'Noto Serif SC', serif;
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--rice-paper);
    letter-spacing: 0.08em;
    margin-bottom: 0.6rem;
}
.app-header .vermilion-rule {
    width: 48px;
    height: 3px;
    background: var(--vermillion);
    margin: 0 auto 0.8rem auto;
    border-radius: 1px;
}
.app-header .subtitle {
    font-size: 0.85rem;
    color: var(--aged-ink);
    letter-spacing: 0.04em;
    font-weight: 400;
}

/* ── Status / Toast ── */
.stAlert[data-baseweb="notification"] {
    background: var(--slate);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    color: var(--aged-ink);
}

/* ── Chat Input ── */
.stChatInput textarea {
    background: var(--slate) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--rice-paper) !important;
    font-size: 0.95rem !important;
    caret-color: var(--vermillion) !important;
}
.stChatInput textarea::placeholder {
    color: var(--aged-ink) !important;
}
.stChatInput textarea:focus {
    border-color: var(--vermillion) !important;
    box-shadow: 0 0 0 2px var(--vermillion-dim) !important;
}

/* ── Chat Messages ── */
.stChatMessage {
    background: transparent !important;
    padding: 0.75rem 0 !important;
}
.stChatMessage [data-testid="chatAvatarIcon-user"] {
    background: var(--vermillion) !important;
}
.stChatMessage [data-testid="chatAvatarIcon-assistant"] {
    background: var(--slate) !important;
    border: 1px solid var(--border);
}

/* Assistant message: subtle vermillion left accent */
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"])
    .stMarkdown {
    border-left: 3px solid var(--vermillion);
    padding-left: 1rem;
    margin-left: 0;
}

/* ── Typography ── */
.stMarkdown {
    color: var(--rice-paper);
    font-size: 0.95rem;
    line-height: 1.75;
}
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    font-family: 'Noto Serif SC', serif;
    color: var(--rice-paper);
}
.stMarkdown strong {
    color: inherit;
}
.stMarkdown p {
    margin-bottom: 0.6rem;
}

/* ── Expanders (Sources) ── */
.streamlit-expanderHeader {
    background: var(--slate) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    color: var(--aged-ink) !important;
    font-size: 0.82rem !important;
    padding: 0.5rem 0.75rem !important;
}
.streamlit-expanderHeader:hover {
    border-color: var(--vermillion) !important;
}
.streamlit-expanderContent {
    background: var(--slate) !important;
    border: 1px solid var(--border) !important;
    border-top: none !important;
    border-radius: 0 0 var(--radius) var(--radius) !important;
    padding: 0.75rem !important;
}

/* ── Metrics (Source Scores) ── */
[data-testid="stMetric"] {
    background: var(--ink-black);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 0.5rem;
}
[data-testid="stMetric"] label {
    color: var(--aged-ink) !important;
    font-size: 0.72rem !important;
}
[data-testid="stMetricValue"] {
    color: var(--vermillion) !important;
    font-family: 'Noto Serif SC', serif;
    font-size: 1.1rem !important;
}

/* ── Divider ── */
hr {
    border-color: var(--border) !important;
    margin: 0.5rem 0 !important;
}

/* ── Checkbox ── */
.stCheckbox label span {
    color: var(--aged-ink) !important;
    font-size: 0.82rem !important;
}

/* ── Spinner / Progress ── */
.stProgress > div > div {
    background: var(--vermillion) !important;
}
.stSpinner {
    border-top-color: var(--vermillion) !important;
}

/* ── Footer ── */
.app-footer {
    text-align: center;
    padding: 1.5rem 0;
    color: var(--aged-ink);
    font-size: 0.75rem;
    letter-spacing: 0.03em;
    opacity: 0.6;
}
.app-footer span {
    color: var(--vermillion);
    opacity: 0.7;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--ink-black); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--aged-ink); }

/* ── Selection ── */
::selection {
    background: var(--vermillion-dim);
    color: var(--rice-paper);
}
</style>
""", unsafe_allow_html=True)


# ── Cached initialization ──


@st.cache_resource(show_spinner=False)
def load_agent():
    """Load all components and return compiled agent graph."""
    with st.spinner("加载嵌入模型..."):
        embeddings = create_embeddings(mode=settings.embedding_mode)

    with st.spinner("加载向量库..."):
        manager = VectorStoreManager(embeddings, str(resolve_path(settings.chroma_persist_dir)))
        store = manager.load()

    with st.spinner("加载 BM25 索引..."):
        bm25 = BM25Index.load(str(resolve_path("data/bm25_index.pkl")))

    with st.spinner("初始化 LLM..."):
        llm = ChatDeepSeek(model=settings.llm_model_name, temperature=settings.llm_temperature,
                           max_tokens=settings.llm_max_tokens)

    with st.spinner("构建 Agent 工作流..."):
        init_tools(llm, store, bm25)
        graph = build_agent_graph()

    return graph


def run_query(graph, question: str, progress_bar, status_text) -> dict:
    """Run agent pipeline."""
    status_text.text("查询优化中...")
    progress_bar.progress(15)

    result = graph.invoke({
        "query": question,
        "max_retries": 2,
        "attempt": 0,
    })
    progress_bar.progress(100)
    status_text.text("")
    return result


# ── Header ──

st.markdown("""
<div class="app-header">
    <h1>刑法问答</h1>
    <div class="vermilion-rule"></div>
    <p class="subtitle">
        中华人民共和国刑法 &middot; Agentic RAG 智能检索
    </p>
</div>
""", unsafe_allow_html=True)

# ── Load agent ──

graph = load_agent()

# ── Input bar ──

col_q, col_d = st.columns([7, 1])
with col_q:
    question = st.chat_input("输入刑法相关问题...")
with col_d:
    show_detail = st.checkbox("详情", value=False)

# ── Chat history ──

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            label = f"参考来源 · {len(msg['sources'])} 页"
            with st.expander(label, expanded=False):
                cols = st.columns(min(len(msg["sources"]), 3))
                for i, s in enumerate(msg["sources"]):
                    with cols[i % 3]:
                        score = s.get("rerank_score", 0)
                        st.metric(f"第 {s.get('page', '?')} 页", f"{score:.2f}")
                        st.caption(s.get("snippet", "")[:180])

# ── Handle question ──

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            result = run_query(graph, question, progress_bar, status_text)

            answer = result.get("answer", "抱歉，处理出错。")
            sources = result.get("sources", [])
            attempt = result.get("attempt", "?")
            assess = result.get("assess_reason", "")
            feedback = result.get("reflection_feedback", "")

            st.markdown(answer)

            if sources:
                label = f"参考来源 · {len(sources)} 页 · 检索 {attempt} 次"
                with st.expander(label, expanded=True):
                    cols = st.columns(min(len(sources), 3))
                    for i, s in enumerate(sources):
                        with cols[i % 3]:
                            score = s.get("rerank_score", 0)
                            st.metric(f"第 {s.get('page', '?')} 页", f"{score:.2f}")
                            st.caption(s.get("snippet", "")[:180])

            if show_detail:
                with st.expander("检索与自检详情", expanded=False):
                    st.caption(f"检索尝试次数：{attempt}")
                    if assess:
                        st.text(f"评估：{assess[:400]}")
                    if feedback:
                        st.text(f"自检：{feedback[:400]}")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })

        except Exception as e:
            st.error(f"查询出错：{e}")
            import traceback
            with st.expander("错误详情"):
                st.code(traceback.format_exc())

# ── Footer ──

st.markdown("""
<div class="app-footer">
    LangGraph &nbsp;<span>&middot;</span>&nbsp; Chroma &nbsp;<span>&middot;</span>&nbsp;
    BM25 &nbsp;<span>&middot;</span>&nbsp; Cross-Encoder &nbsp;<span>&middot;</span>&nbsp;
    DeepSeek
</div>
""", unsafe_allow_html=True)
