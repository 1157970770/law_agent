"""Chinese Criminal Law Q&A — Full-Featured Chat Assistant.

Usage:
    streamlit run app.py
    D:/anaconda/envs/new01/Scripts/streamlit.exe run app.py
"""

import sys, os, time, pickle, uuid, re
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
import html
import streamlit.components.v1 as components

# ═══════════════════════════════════════════════════════════════
# SVG Avatars
# ═══════════════════════════════════════════════════════════════

# Assistant: Chinese law gavel (法槌) in vermillion
GAVEL_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40">
  <defs>
    <linearGradient id="g" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#2a3240"/>
      <stop offset="100%" stop-color="#1c212a"/>
    </linearGradient>
  </defs>
  <circle cx="20" cy="20" r="19" fill="url(#g)" stroke="#c43a31" stroke-width="1.5"/>
  <rect x="15" y="22" width="10" height="5" rx="1.5" fill="#e3d9c8" opacity="0.9"/>
  <rect x="17" y="18" width="6" height="5" rx="1.5" fill="#e3d9c8" opacity="0.9"/>
  <rect x="8" y="16" width="24" height="4" rx="2" fill="#c43a31"/>
  <rect x="5" y="12" width="30" height="4" rx="2" fill="#c43a31"/>
</svg>"""

# User: justice scales emoji wrapped in styled circle
USER_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40" viewBox="0 0 40 40">
  <defs>
    <linearGradient id="ug" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#c43a31"/>
      <stop offset="100%" stop-color="#8b1a1a"/>
    </linearGradient>
  </defs>
  <circle cx="20" cy="20" r="19" fill="url(#ug)"/>
  <text x="20" y="27" text-anchor="middle" font-size="20" fill="#e3d9c8">⚖️</text>
</svg>"""

# ═══════════════════════════════════════════════════════════════
# Page Config & CSS
# ═══════════════════════════════════════════════════════════════

st.set_page_config(page_title="刑法问答", page_icon="⚖️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@400;600;700&display=swap');

:root {
    --ink: #14181f; --slate: #1c212a; --slate2: #242b36;
    --verm: #c43a31; --verm-dim: rgba(196,58,49,0.12); --verm-glow: rgba(196,58,49,0.25);
    --paper: #e3d9c8; --aged: #8b8579; --bdr: #2a3240;
}
.stApp { background: var(--ink); }
.main .block-container { max-width: 820px; padding: 1rem 1.5rem 4rem; }

/* ── Header ── */
.app-header { text-align: center; padding: 1rem 0 0.5rem; }
.app-header h1 { font-family: 'Noto Serif SC', serif; font-size: 1.8rem; font-weight: 700; color: var(--paper); letter-spacing: 0.06em; margin:0; }
.app-header .rule { width: 40px; height: 2px; background: var(--verm); margin: 0.5rem auto; border-radius: 1px; }
.app-header .sub { font-size: 0.78rem; color: var(--aged); }

/* ── Chat input ── */
.stChatInput textarea {
    background: var(--slate) !important; border: 1px solid var(--bdr) !important;
    border-radius: 8px !important; color: var(--paper) !important; font-size: 0.95rem !important;
    caret-color: var(--verm) !important; padding: 0.75rem 1rem !important;
}
.stChatInput textarea::placeholder { color: var(--aged) !important; }
.stChatInput textarea:focus { border-color: var(--bdr) !important; box-shadow: none !important; }

/* ── Messages ── */
.stChatMessage { background: transparent !important; padding: 0.4rem 0 !important; margin-bottom: 0.25rem !important; }

/* Avatar styling */
[data-testid="chatAvatarIcon-user"], [data-testid="chatAvatarIcon-assistant"] {
    width: 40px !important; height: 40px !important;
}
[data-testid="chatAvatarIcon-user"] svg, [data-testid="chatAvatarIcon-assistant"] svg {
    width: 40px !important; height: 40px !important;
    border-radius: 50% !important;
}

/* AI message: left vermillion bar */
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) .stMarkdown {
    border-left: 3px solid var(--verm); padding-left: 1rem;
}

.stMarkdown { color: var(--paper); font-size: 0.93rem; line-height: 1.8; }
.stMarkdown h1,.stMarkdown h2,.stMarkdown h3 { font-family: 'Noto Serif SC', serif; color: var(--paper); }
.stMarkdown code { color: var(--verm); font-size: 0.88rem; }

/* ── Feedback ── */
div[data-testid="stFeedback"] { margin-top: 0.3rem; }
div[data-testid="stFeedback"] button { color: var(--aged) !important; }
div[data-testid="stFeedback"] button:hover { color: var(--paper) !important; }

/* ── Suggested questions (pills) ── */
div[data-testid="stPills"] { margin-top: 0.5rem; }
div[data-testid="stPills"] button {
    background: var(--slate) !important; border: 1px solid var(--bdr) !important;
    color: var(--aged) !important; font-size: 0.82rem !important;
    border-radius: 16px !important; padding: 0.25rem 0.75rem !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stPills"] button:hover {
    border-color: var(--verm) !important; color: var(--paper) !important;
    background: var(--slate2) !important; box-shadow: 0 0 8px var(--verm-dim) !important;
}
div[data-testid="stPills"] button[data-selected="true"] {
    background: var(--verm-dim) !important; border-color: var(--verm) !important;
    color: var(--verm) !important;
}

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: var(--slate) !important; border: 1px solid var(--bdr) !important;
    border-radius: 6px !important; color: var(--aged) !important; font-size: 0.78rem !important;
    padding: 0.4rem 0.7rem !important; transition: border-color 0.2s ease !important;
}
.streamlit-expanderHeader:hover { border-color: var(--verm) !important; }
.streamlit-expanderContent { background: var(--slate) !important; border: 1px solid var(--bdr) !important; border-top: none !important; border-radius: 0 0 6px 6px !important; }

/* ── Status / progress ── */
div[data-testid="stStatus"] > div { background: var(--slate) !important; border: 1px solid var(--bdr) !important; border-radius: 8px !important; }
.stProgress > div > div { background: var(--verm) !important; }

/* ── Copy button ── */
div[data-testid="stCopyButton"] button {
    background: var(--slate) !important; border: 1px solid var(--bdr) !important;
    color: var(--aged) !important; border-radius: 4px !important;
    font-size: 0.78rem !important; padding: 0.15rem 0.5rem !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stCopyButton"] button:hover {
    border-color: var(--verm) !important; color: var(--paper) !important;
}

hr { border-color: var(--bdr) !important; }
.stCaption { color: var(--aged) !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] { background: var(--slate); border-right: 1px solid var(--bdr); }
[data-testid="stSidebar"] .stMarkdown { color: var(--paper); font-size: 0.85rem; }
[data-testid="stSidebar"] button {
    background: var(--slate2) !important; border: 1px solid var(--bdr) !important;
    color: var(--paper) !important; border-radius: 6px !important; transition: all 0.2s ease !important;
}
[data-testid="stSidebar"] button:hover { border-color: var(--verm) !important; }
[data-testid="stSidebar"] input {
    background: var(--slate2) !important; border: 1px solid var(--bdr) !important;
    color: var(--paper) !important; border-radius: 6px !important;
    caret-color: var(--verm) !important;
}
[data-testid="stSidebar"] input:focus { border-color: var(--verm) !important; }
[data-testid="stSidebar"] input::placeholder { color: var(--aged) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--ink); }
::-webkit-scrollbar-thumb { background: var(--bdr); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# Session State
# ═══════════════════════════════════════════════════════════════

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_titles" not in st.session_state:
    st.session_state.chat_titles = {"current": "新对话"}


def new_chat():
    """Reset session for a fresh conversation."""
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.messages = []
    st.session_state.pop("pending_question", None)


# ═══════════════════════════════════════════════════════════════
# Load Agent (cached)
# ═══════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_heavy_models():
    """One-time init for heavy models (cached across runs)."""
    with st.spinner("Embedding..."):
        embeddings = create_embeddings(mode=settings.embedding_mode)

    with st.spinner("VectorStore..."):
        manager = VectorStoreManager(embeddings, str(resolve_path(settings.chroma_persist_dir)))
        store = manager.load()

    with st.spinner("BM25..."):
        pkl_file = str(resolve_path("data/bm25_index.pkl"))
        with open(pkl_file, "rb") as f:
            data = pickle.load(f)
        bm25 = BM25Index()
        bm25._documents = data["documents"]
        bm25._corpus = data["corpus"]
        bm25._bm25 = BM25Okapi(bm25._corpus)

    return store, bm25


def create_llm():
    """Create a fresh LLM client (NOT cached — avoids httpx client closure)."""
    return ChatDeepSeek(
        model=settings.llm_model_name,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )


def build_graphs(llm, store, bm25):
    """Build LangGraph instances (NOT cached — reuses cached models)."""
    from legal_agent.agent.tools import init_tools
    from legal_agent.agent.graph import build_agent_graph, build_retrieval_graph
    init_tools(llm, store, bm25)
    graph, memory = build_agent_graph()
    retrieval_graph = build_retrieval_graph()
    return graph, memory, retrieval_graph


store, bm25 = load_heavy_models()
llm = create_llm()
graph, memory, retrieval_graph = build_graphs(llm, store, bm25)

# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════

_SUGGESTION_PROMPT = """根据以下刑法问题和回答，生成3个用户可能追问的简短问题（每个不超过20字）。

## 用户问题
{question}

## 回答摘要
{answer_summary}

请直接输出3个问题，每行一个，不要编号，不要其他文字。"""


@st.cache_data(show_spinner=False, ttl=300)
def _generate_suggestions_cached(question: str, answer_summary: str) -> list[str]:
    """Generate follow-up question suggestions via LLM (cached for 5 min)."""
    try:
        prompt = _SUGGESTION_PROMPT.format(
            question=question[:500],
            answer_summary=answer_summary[:500],
        )
        response = llm.invoke(prompt)
        lines = [l.strip() for l in response.content.strip().split("\n") if l.strip()]
        # Filter out numbered prefixes and empty lines
        cleaned = []
        for line in lines:
            line = re.sub(r'^[\d\.\s、]+', '', line).strip()
            if line and len(line) <= 30:
                cleaned.append(line)
        return cleaned[:3]
    except Exception:
        return []


def generate_suggestions(question: str, answer: str) -> list[str]:
    """Returns up to 3 follow-up question suggestions, with fallback."""
    if not answer or len(answer) < 20:
        return []
    try:
        result = _generate_suggestions_cached(question, answer[:400])
        if result:
            return result
    except Exception:
        pass
    # Fallback: common follow-up patterns based on keywords
    fallbacks = []
    if "正当防卫" in question:
        fallbacks = ["防卫过当如何认定？", "特殊防卫权是什么？", "正当防卫的限度条件？"]
    elif "盗窃" in question or "抢劫" in question:
        fallbacks = ["盗窃罪的量刑标准？", "累犯如何认定？", "自首对量刑的影响？"]
    elif "诈骗" in question:
        fallbacks = ["诈骗罪的立案标准？", "合同诈骗与诈骗罪的区别？", "电信诈骗如何量刑？"]
    elif "故意伤害" in question:
        fallbacks = ["故意伤害罪的量刑？", "轻伤与重伤的界定？", "正当防卫与故意伤害的界限？"]
    else:
        fallbacks = ["相关法条有哪些？", "量刑标准是什么？", "有没有司法解释？"]
    return fallbacks


def get_chat_history_for_graph(messages: list[dict]) -> list[dict]:
    """Convert session messages to graph-compatible chat_history."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def render_copy_button(text: str, key: str):
    """Render a copy-to-clipboard button using a Streamlit component iframe."""
    escaped = html.escape(text)
    components.html(f"""
    <html>
    <head><style>
        .cb-btn {{
            background: #242b36; border: 1px solid #2a3240; color: #8b8579;
            border-radius: 4px; padding: 2px 10px; font-size: 12px;
            cursor: pointer; transition: all 0.2s;
        }}
        .cb-btn:hover {{ border-color: #c43a31; color: #e3d9c8; }}
    </style></head>
    <body style="margin:0;padding:0;">
    <button class="cb-btn" onclick="
        var txt = document.getElementById('txt').value;
        if (navigator.clipboard && navigator.clipboard.writeText) {{
            navigator.clipboard.writeText(txt).then(function() {{
                this.textContent = '✓ 已复制';
            }}.bind(document.getElementById('btn')));
        }} else {{
            var ta = document.createElement('textarea');
            ta.value = txt; ta.style.position = 'fixed'; ta.style.left = '-9999px';
            document.body.appendChild(ta);
            ta.select(); document.execCommand('copy'); document.body.removeChild(ta);
            document.getElementById('btn').textContent = '✓ 已复制';
        }}
        setTimeout(function(){{ document.getElementById('btn').textContent = '📋 复制'; }}, 2000);
    " id="btn">📋 复制</button>
    <textarea id="txt" style="display:none;">{escaped}</textarea>
    </body>
    </html>
    """, height=32)


# ═══════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### ⚖️ 刑法问答")
    st.markdown("中华人民共和国刑法 · RAG Agent")
    st.divider()

    if st.button("＋ 新对话", use_container_width=True):
        new_chat()
        st.rerun()

    st.divider()

    # Search
    search_query = st.text_input(
        "🔍 搜索对话",
        placeholder="输入关键词搜索历史...",
        key="search_input",
    )

    st.divider()
    st.caption(f"会话 ID: {st.session_state.thread_id[:8]}...")
    st.caption(f"消息数: {len(st.session_state.messages)}")

# ═══════════════════════════════════════════════════════════════
# Header
# ═══════════════════════════════════════════════════════════════

st.markdown("""
<div class="app-header">
    <h1>刑法问答</h1>
    <div class="rule"></div>
    <p class="sub">中华人民共和国刑法 &middot; Agentic RAG 智能检索</p>
</div>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════
# Chat History Rendering
# ═══════════════════════════════════════════════════════════════

# Filter messages by search query
display_messages = st.session_state.messages
if search_query:
    display_messages = [
        m for m in st.session_state.messages
        if search_query.lower() in m["content"].lower()
    ]
    if display_messages:
        st.caption(f"🔍 找到 {len(display_messages)} 条匹配结果")
    else:
        st.caption("🔍 未找到匹配结果")

for i, msg in enumerate(st.session_state.messages):
    # Determine the real index in session_state (for feedback keys)
    real_idx = st.session_state.messages.index(msg)

    avatar = GAVEL_SVG if msg["role"] == "assistant" else USER_SVG

    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and msg["content"]:
            # ── Action bar: copy + feedback ──
            col1, col2, col3 = st.columns([1, 1, 8])

            with col1:
                render_copy_button(
                    text=msg["content"],
                    key=f"copy_{real_idx}",
                )

            with col2:
                fb_key = f"fb_{real_idx}"
                # Restore previous feedback value
                prev_fb = msg.get("feedback")
                if prev_fb is not None:
                    st.session_state[fb_key] = prev_fb

                feedback = st.feedback(
                    "thumbs",
                    key=fb_key,
                    disabled=prev_fb is not None,
                )
                if feedback is not None and prev_fb is None:
                    msg["feedback"] = feedback

            # ── Sources expander ──
            if msg.get("sources"):
                with st.expander(f"📚 参考来源 · {len(msg['sources'])} 条", expanded=False):
                    for s in msg["sources"]:
                        score = s.get("rerank_score", 0)
                        st.caption(f"**第 {s.get('page','?')} 页** · 相关性 {score:.2f}")
                        st.caption(s.get("snippet", "")[:200])
                        st.divider()

            # ── Suggested follow-up questions (last assistant message only) ──
            is_last = (real_idx == len(st.session_state.messages) - 1)
            if is_last and not search_query:
                # Use cached suggestions or generate new
                if "suggestions" not in msg:
                    msg["suggestions"] = generate_suggestions(
                        question=st.session_state.messages[real_idx - 1]["content"] if real_idx > 0 else "",
                        answer=msg["content"],
                    )

                suggestions = msg.get("suggestions", [])
                if suggestions:
                    st.caption("💡 可能感兴趣的问题：")
                    selected = st.pills(
                        "建议追问",
                        options=suggestions,
                        key=f"pills_{real_idx}",
                        label_visibility="collapsed",
                    )
                    if selected:
                        st.session_state.pending_question = selected

# ═══════════════════════════════════════════════════════════════
# Chat Input & Streaming
# ═══════════════════════════════════════════════════════════════

from legal_agent.agent.tools import _answer_generator


def build_sources_from_docs(documents: list) -> list[dict]:
    """Build sources list from reranked documents."""
    sources = []
    seen_pages = set()
    for doc in documents:
        page = doc.metadata.get("page", "?")
        if page not in seen_pages:
            seen_pages.add(page)
            sources.append({
                "source": doc.metadata.get("source", "刑法"),
                "page": page,
                "snippet": doc.page_content[:200],
                "rerank_score": doc.metadata.get("rerank_score"),
            })
    return sources


# Check for pending question from suggestion pills
question = st.session_state.pop("pending_question", None)
if not question:
    question = st.chat_input("输入刑法问题，支持追问...")

if question:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user", avatar=USER_SVG):
        st.markdown(question)

    with st.chat_message("assistant", avatar=GAVEL_SVG):
        try:
            t0 = time.time()

            # Build chat_history from previous messages (exclude current user msg)
            chat_history = get_chat_history_for_graph(st.session_state.messages[:-1])

            # ── Step 1: Retrieval + Reranking ──
            with st.spinner("检索中..."):
                retrieval_state = retrieval_graph.invoke({
                    "query": question,
                    "chat_history": chat_history,
                })
                reranked_docs = retrieval_state.get("reranked_docs", [])

            # ── Step 2: Stream LLM answer ──
            token_stream = _answer_generator.generate_stream(
                question, reranked_docs, chat_history=chat_history,
            )
            full_answer = st.write_stream(token_stream)

            # ── Step 3: Build sources ──
            sources = build_sources_from_docs(reranked_docs)

            elapsed = time.time() - t0

            # Show timing
            st.caption(f"⏱️ {elapsed:.0f}s")

            # ── Action bar: copy + feedback ──
            col1, col2, col3 = st.columns([1, 1, 8])
            real_idx = len(st.session_state.messages)  # index of the new message

            with col1:
                render_copy_button(
                    text=full_answer,
                    key=f"copy_{real_idx}",
                )

            with col2:
                st.feedback("thumbs", key=f"fb_{real_idx}")

            # ── Sources ──
            if sources:
                with st.expander(f"📚 参考来源 · {len(sources)} 条 · {elapsed:.0f}s", expanded=False):
                    cols = st.columns(min(len(sources), 2))
                    for j, s in enumerate(sources):
                        with cols[j % 2]:
                            st.metric(
                                f"第 {s.get('page', '?')} 页",
                                f"{s.get('rerank_score', 0):.2f}",
                            )
                            st.caption(s.get("snippet", "")[:200])

            # ── Suggested questions ──
            suggestions = generate_suggestions(question, full_answer)
            if suggestions:
                st.caption("💡 可能感兴趣的问题：")
                selected = st.pills(
                    "建议追问",
                    options=suggestions,
                    key=f"pills_new_{real_idx}",
                    label_visibility="collapsed",
                )
                if selected:
                    st.session_state.pending_question = selected

            # ── Update chat_history for next turn ──
            chat_history.append({"role": "user", "content": question})
            chat_history.append({"role": "assistant", "content": full_answer})

            # ── Save message ──
            new_msg = {
                "role": "assistant",
                "content": full_answer,
                "sources": sources,
                "suggestions": suggestions,
            }

            fb_val = st.session_state.get(f"fb_{real_idx}")
            if fb_val is not None:
                new_msg["feedback"] = fb_val

            st.session_state.messages.append(new_msg)

            # If a suggestion was clicked, rerun to process it
            if st.session_state.get("pending_question"):
                st.rerun()

        except Exception as e:
            st.error(f"查询失败：{e}")
            import traceback
            with st.expander("错误详情"):
                st.code(traceback.format_exc())
