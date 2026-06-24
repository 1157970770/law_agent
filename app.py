"""Chinese Criminal Law Q&A — Streamlit UI.

Usage:
    streamlit run app.py
"""

import sys, os, time, pickle
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["HF_HOME"] = "D:/huggingface_cache"

import streamlit as st
import warnings
warnings.filterwarnings("ignore")

from legal_agent.config import settings, resolve_path
from legal_agent.embeddings.embedding_factory import create_embeddings
from legal_agent.vectorstore.store_manager import VectorStoreManager
from legal_agent.vectorstore.bm25_index import BM25Index
from langchain_deepseek import ChatDeepSeek
from rank_bm25 import BM25Okapi

# ── Page config ──
st.set_page_config(page_title="中国刑法问答", page_icon="⚖️", layout="wide")

# ── Design: "Legal Ink" ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@400;600;700&display=swap');
:root {
    --ink-black: #14181f;
    --slate: #1c212a;
    --vermillion: #c43a31;
    --vermillion-dim: rgba(196,58,49,0.15);
    --rice-paper: #e3d9c8;
    --aged-ink: #8b8579;
    --border: #2a3240;
    --radius: 6px;
}
.stApp { background: var(--ink-black); }
.main .block-container { max-width: 780px; padding: 2rem 1rem 4rem 1rem; }

.app-header { text-align: center; padding: 1.5rem 0; }
.app-header h1 { font-family: 'Noto Serif SC', serif; font-size: 2rem; font-weight: 700; color: var(--rice-paper); letter-spacing: 0.08em; margin-bottom: 0.5rem; }
.app-header .rule { width: 48px; height: 3px; background: var(--vermillion); margin: 0 auto 0.6rem auto; border-radius: 1px; }
.app-header .sub { font-size: 0.85rem; color: var(--aged-ink); letter-spacing: 0.04em; }

.stChatInput textarea {
    background: var(--slate) !important; border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important; color: var(--rice-paper) !important;
    font-size: 0.95rem !important; caret-color: var(--vermillion) !important;
}
.stChatInput textarea::placeholder { color: var(--aged-ink) !important; }
.stChatInput textarea:focus { border-color: var(--vermillion) !important; box-shadow: 0 0 0 2px var(--vermillion-dim) !important; }

div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) .stMarkdown {
    border-left: 3px solid var(--vermillion); padding-left: 1rem;
}
.stChatMessage [data-testid="chatAvatarIcon-user"] { background: var(--vermillion) !important; }
.stChatMessage [data-testid="chatAvatarIcon-assistant"] { background: var(--slate) !important; border: 1px solid var(--border); }

.stMarkdown { color: var(--rice-paper); font-size: 0.95rem; line-height: 1.75; }
.stMarkdown h1,.stMarkdown h2,.stMarkdown h3 { font-family: 'Noto Serif SC', serif; color: var(--rice-paper); }

.streamlit-expanderHeader {
    background: var(--slate) !important; border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important; color: var(--aged-ink) !important; font-size: 0.82rem !important;
}
.streamlit-expanderHeader:hover { border-color: var(--vermillion) !important; }
.streamlit-expanderContent { background: var(--slate) !important; border: 1px solid var(--border) !important; border-radius: 0 0 var(--radius) var(--radius) !important; }

.stProgress > div > div { background: var(--vermillion) !important; }
.stSpinner { border-top-color: var(--vermillion) !important; }

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--ink-black); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }

.app-footer { text-align: center; padding: 1.5rem 0; color: var(--aged-ink); font-size: 0.75rem; opacity: 0.6; }
.app-footer span { color: var(--vermillion); }
</style>
""", unsafe_allow_html=True)

# ── Loading ──

@st.cache_resource(show_spinner=False)
def load_agent():
    """One-time init: load all components, return compiled graph."""
    log = []
    def step(msg):
        log.append(msg)

    with st.spinner("Embedding model..."):
        embeddings = create_embeddings(mode=settings.embedding_mode)
        step("Embeddings OK")

    with st.spinner("VectorStore..."):
        manager = VectorStoreManager(embeddings, str(resolve_path(settings.chroma_persist_dir)))
        store = manager.load()
        step(f"Chroma OK ({store._collection.count()} docs)")

    with st.spinner("BM25 index..."):
        pkl_file = str(resolve_path("data/bm25_index.pkl"))
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)
        bm25 = BM25Index()
        bm25._documents = data["documents"]
        bm25._corpus = data["corpus"]
        bm25._bm25 = BM25Okapi(bm25._corpus)
        step(f"BM25 OK ({len(bm25._documents)} docs)")

    with st.spinner("LLM..."):
        llm = ChatDeepSeek(
            model=settings.llm_model_name,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        step(f"LLM OK ({settings.llm_model_name})")

    with st.spinner("Agent graph..."):
        from legal_agent.agent.tools import init_tools
        from legal_agent.agent.graph import build_agent_graph
        init_tools(llm, store, bm25)
        graph = build_agent_graph()
        step("Graph OK")

    return graph

# ── Header ──
st.markdown("""
<div class="app-header">
    <h1>刑法问答</h1>
    <div class="rule"></div>
    <p class="sub">中华人民共和国刑法 · Agentic RAG</p>
</div>
""", unsafe_allow_html=True)

# ── Init ──
graph = load_agent()

# ── Session ──
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── History ──
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"Sources · {len(msg['sources'])}", expanded=False):
                for s in msg["sources"]:
                    score = s.get("rerank_score", 0)
                    st.caption(f"p. {s.get('page','?')} | score={score:.2f}")
                    st.caption(s.get("snippet", "")[:200])

# ── Input ──
question = st.chat_input("输入刑法问题...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        pbar = st.progress(0)
        status = st.empty()

        try:
            t0 = time.time()

            status.text("Querying...")
            pbar.progress(20)

            result = graph.invoke({
                "query": question,
                "max_retries": 2,
                "attempt": 0,
            })

            pbar.progress(100)
            status.empty()
            elapsed = time.time() - t0

            answer = result.get("answer", "Error: no answer.")
            sources = result.get("sources", [])

            st.markdown(answer)

            if sources:
                with st.expander(f"Sources · {len(sources)} · {elapsed:.0f}s", expanded=True):
                    cols = st.columns(min(len(sources), 3))
                    for i, s in enumerate(sources):
                        with cols[i % 3]:
                            st.metric(
                                f"Page {s.get('page', '?')}",
                                f"{s.get('rerank_score', 0):.2f}",
                            )
                            st.caption(s.get("snippet", "")[:180])

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })

        except Exception as e:
            st.error(f"Error: {e}")
            import traceback
            with st.expander("Details"):
                st.code(traceback.format_exc())

# ── Footer ──
st.markdown("""
<div class="app-footer">
    LangGraph <span>·</span> Chroma <span>·</span> BM25 <span>·</span> Cross-Encoder <span>·</span> DeepSeek
</div>
""", unsafe_allow_html=True)
