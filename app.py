"""Streamlit UI for Chinese Criminal Law Q&A Agent.

Usage:
    streamlit run app.py
    or
    python -m streamlit run app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="中国刑法问答助手",
    page_icon="⚖️",
    layout="wide",
)

# ── Cached initialization (runs once) ──


@st.cache_resource(show_spinner=False)
def load_agent():
    """Load all components and return compiled agent graph."""
    from legal_agent.config import settings, resolve_path
    from legal_agent.embeddings.embedding_factory import create_embeddings
    from legal_agent.vectorstore.store_manager import VectorStoreManager
    from legal_agent.vectorstore.bm25_index import BM25Index
    from langchain_core.documents import Document
    from langchain_deepseek import ChatDeepSeek
    from legal_agent.agent.tools import init_tools
    from legal_agent.agent.graph import build_agent_graph

    with st.spinner("加载嵌入模型..."):
        embeddings = create_embeddings(mode=settings.embedding_mode)

    with st.spinner("加载向量库..."):
        manager = VectorStoreManager(embeddings, str(resolve_path(settings.chroma_persist_dir)))
        store = manager.load()

    with st.spinner("构建 BM25 索引..."):
        all_docs = store.get()
        bm25 = BM25Index()
        bm25_docs = [
            Document(
                page_content=text,
                metadata=(all_docs.get("metadatas", [])[i] if all_docs.get("metadatas") else {}) or {},
            )
            for i, text in enumerate(all_docs.get("documents", []))
        ]
        bm25.build(bm25_docs)

    with st.spinner("初始化 LLM..."):
        llm = ChatDeepSeek(model=settings.llm_model_name, temperature=settings.llm_temperature,
                           max_tokens=settings.llm_max_tokens)

    with st.spinner("构建 Agent 工作流..."):
        init_tools(llm, store, bm25)
        graph = build_agent_graph()

    return graph


# ── Run query ──


def run_query(graph, question: str, progress_bar, status_text) -> dict:
    """Run agent with progress updates."""
    status_text.text("查询优化中...")
    progress_bar.progress(10)

    result = graph.invoke({
        "query": question,
        "max_retries": 2,
        "attempt": 0,
    })
    progress_bar.progress(100)
    status_text.text("完成")

    return result


# ── Main UI ──

st.title("⚖️ 中国刑法问答助手")
st.caption("基于《中华人民共和国刑法》全文的 Agentic RAG 智能问答系统")

# Load agent once
graph = load_agent()
st.success("知识库就绪 — 刑法全文已加载，可开始提问")

# Divider
st.divider()

# Input
col1, col2 = st.columns([6, 1])
with col1:
    question = st.chat_input("请输入您想咨询的刑法问题...")
with col2:
    show_detail = st.checkbox("详情", value=False, help="显示检索过程详情")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📚 参考来源 ({len(msg['sources'])} 页)", expanded=False):
                for s in msg["sources"]:
                    st.caption(
                        f"第{s.get('page', '?')}页 · 得分 {s.get('rerank_score', 0):.2f}")
                    st.text(s.get("snippet", "")[:300])

# Handle new question
if question:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Run agent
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

            # Sources (always show)
            if sources:
                with st.expander(f"📚 参考来源 ({len(sources)} 页 · 检索 {attempt} 次)", expanded=True):
                    cols = st.columns(min(len(sources), 3))
                    for i, s in enumerate(sources):
                        with cols[i % 3]:
                            score = s.get("rerank_score", 0)
                            st.metric(
                                f"第{s.get('page', '?')}页",
                                f"{score:.2f}",
                                delta=None,
                            )
                            st.caption(s.get("snippet", "")[:200])

            # Detail panel
            if show_detail:
                with st.expander("🔍 检索详情", expanded=False):
                    st.caption(f"检索尝试: {attempt}")
                    if assess:
                        st.text(f"评估: {assess}")
                    if feedback:
                        st.text(f"自检: {feedback[:300]}")

            # Save to history
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": sources,
            })

        except Exception as e:
            st.error(f"查询出错: {e}")
            import traceback
            with st.expander("错误详情"):
                st.code(traceback.format_exc())

st.divider()
st.caption(
    "技术栈: LangGraph + Chroma + BM25 + Cross-Encoder Reranking + DeepSeek LLM"
    " | 数据: 《中华人民共和国刑法》153页全文"
)
