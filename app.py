"""Chinese Criminal Law Q&A — Full-Featured Chat Assistant.

Usage:
    streamlit run app.py
    D:/anaconda/envs/base_python/Scripts/streamlit.exe run app.py
"""

import sys, os, time, uuid, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["HF_HOME"] = "D:/huggingface_cache"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # fix PyTorch OpenMP crash (must override, not setdefault)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import streamlit as st
import warnings
warnings.filterwarnings("ignore")

from legal_agent.config import settings, resolve_path
from legal_agent.embeddings.embedding_factory import create_embeddings
from legal_agent.vectorstore.store_manager import VectorStoreManager
from legal_agent.vectorstore.bm25_index import BM25Index
from langchain_deepseek import ChatDeepSeek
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

st.set_page_config(page_title="中国法律智能问答", page_icon="⚖️", layout="wide")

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
.stChatInput textarea:focus { border-color: var(--verm) !important; box-shadow: 0 0 0 2px var(--verm-dim) !important; }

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

# conversations: {thread_id: {title, messages, created_at, updated_at}}
if "conversations" not in st.session_state:
    st.session_state.conversations = {}
if "qa_cache" not in st.session_state:
    st.session_state.qa_cache: dict[str, dict] = {}
if "_msg_dirty" not in st.session_state:
    st.session_state._msg_dirty = False

# Ensure current conversation has an entry
_cur = st.session_state.thread_id
if _cur not in st.session_state.conversations:
    st.session_state.conversations[_cur] = {
        "title": "新对话",
        "messages": [],
        "created_at": time.time(),
        "updated_at": time.time(),
    }


def _save_current():
    """Sync session messages into the conversations dict (only if dirty)."""
    if not st.session_state.get("_msg_dirty", True):
        return
    tid = st.session_state.thread_id
    conv = st.session_state.conversations.get(tid, {})
    conv["messages"] = list(st.session_state.messages)
    conv["updated_at"] = time.time()
    # Auto-title from first user message
    if conv.get("title") == "新对话" and st.session_state.messages:
        first = next((m["content"] for m in st.session_state.messages if m["role"] == "user"), None)
        if first:
            conv["title"] = first[:30] + ("..." if len(first) > 30 else "")
    st.session_state.conversations[tid] = conv
    st.session_state._msg_dirty = False


def new_chat():
    """Save current and start a fresh conversation."""
    _save_current()
    tid = uuid.uuid4().hex
    st.session_state.thread_id = tid
    st.session_state.messages = []
    st.session_state.conversations[tid] = {
        "title": "新对话",
        "messages": [],
        "created_at": time.time(),
        "updated_at": time.time(),
    }
    st.session_state.pop("pending_question", None)
    st.session_state.qa_cache.clear()


def switch_chat(tid: str):
    """Switch to an existing conversation."""
    if tid == st.session_state.thread_id:
        return
    _save_current()
    conv = st.session_state.conversations.get(tid, {})
    st.session_state.thread_id = tid
    st.session_state.messages = list(conv.get("messages", []))
    st.session_state.pop("pending_question", None)
    st.session_state.qa_cache.clear()


# ═══════════════════════════════════════════════════════════════
# Load Agent (cached)
# ═══════════════════════════════════════════════════════════════

@st.cache_resource(show_spinner=False)
def load_heavy_models():
    """One-time init for heavy models (cached across runs).

    Shows a progress bar during cold start. On cache hit, returns instantly.
    Returns (store, bm25, reranker_model) — reranker_model is pre-loaded
    so it survives init_tools() replacement.

    The status widget is rendered inside an st.empty() placeholder and
    cleared after loading so it does not persist in the UI.
    """
    _status_placeholder = st.empty()
    with _status_placeholder.container():
        with st.status("🔧 正在启动系统组件...", expanded=True) as status:
            prog = st.progress(0, text="初始化...")

            # Step 1: Embedding model (~400MB, 5-15s)
            status.update(label="⏳ 加载嵌入模型...")
            prog.progress(10, text="加载嵌入模型 (1/4)")
            embeddings = create_embeddings(mode=settings.embedding_mode)

            # Step 2: Chroma vector store
            status.update(label="⏳ 加载向量库...")
            prog.progress(35, text="加载向量库 (2/4)")
            manager = VectorStoreManager(embeddings, str(resolve_path(settings.chroma_persist_dir)))
            collection_all = getattr(settings, "kb_collection_all", "law_all")
            store = manager.load(collection_all) if manager.exists(collection_all) else manager.load()

            # Step 3: BM25 index
            status.update(label="⏳ 加载 BM25 索引...")
            prog.progress(60, text="加载 BM25 索引 (3/4)")
            bm25 = BM25Index.load(str(resolve_path("data/bm25_index.pkl")))

            # Step 4: CrossEncoder reranker (~1GB, 5-10s)
            status.update(label="⏳ 加载重排序模型...")
            prog.progress(80, text="加载重排序模型 (4/4)")
            reranker_model = _load_reranker_model()

            status.update(label="✅ 系统就绪", state="complete")
            prog.progress(100, text="启动完成，可以开始提问")

    _status_placeholder.empty()  # Clear the loading widget
    return store, bm25, reranker_model


@st.cache_resource(show_spinner=False)
def _load_reranker_model():
    """Load CrossEncoder model once, survive init_tools() replacement."""
    from sentence_transformers import CrossEncoder
    import os
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    return CrossEncoder(
        settings.reranker_model,
        max_length=settings.reranker_max_length,
    )


def create_llm():
    """Create a fresh LLM client (NOT cached — avoids httpx client closure).

    ChatDeepSeek's internal httpx client gets stale across Streamlit
    reruns when cached.  Always creates a new instance so connections
    are fresh.
    """
    return ChatDeepSeek(
        model=settings.llm_model_name,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
    )


def build_graphs(llm, store, bm25, reranker_model=None):
    """Build LangGraph instances (NOT cached — reuses cached models).

    Must be called fresh each time because it receives the perishable `llm`.
    """
    from legal_agent.agent.tools import init_tools
    from legal_agent.agent.graph import build_pipeline_graph, build_agent_graph, build_retrieval_graph
    init_tools(llm, store, bm25, reranker_model)
    pipeline_graph = build_pipeline_graph()
    graph, memory = build_agent_graph()
    retrieval_graph = build_retrieval_graph()
    return pipeline_graph, graph, memory, retrieval_graph


# Show early feedback before heavy model loading begins
_loading_placeholder = st.empty()
_loading_placeholder.info("⚖️ 正在启动法律智能问答系统，首次加载约需 15-30 秒...")

store, bm25, reranker_model = load_heavy_models()
_loading_placeholder.empty()  # Clear loading placeholder once models are ready
llm = create_llm()
pipeline_graph, graph, memory, retrieval_graph = build_graphs(llm, store, bm25, reranker_model)

# ── KB Refresh Scheduler ──
if "kb_scheduler" not in st.session_state:
    from legal_agent.ingestion.scheduler import KBRefreshScheduler
    from legal_agent.config import settings

    if settings.kb_auto_refresh:
        scheduler = KBRefreshScheduler(
            source_dir=str(resolve_path(settings.law_files_dir)),
            categories=getattr(settings, "kb_law_categories", None),
            interval_minutes=settings.kb_refresh_interval_minutes,
        )
        scheduler.start()
        st.session_state.kb_scheduler = scheduler
    else:
        st.session_state.kb_scheduler = None

# ═══════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════

def generate_suggestions(question: str = "") -> list[str]:
    """Get suggestions: inline (from streaming) or keyword fallback."""
    # Try inline suggestions first (populated by generate_stream)
    try:
        inline = agent_tools._answer_generator.suggestions
        if inline:
            return inline
    except Exception:
        pass

    # Fast keyword-based fallback (no LLM call)
    if not question:
        return []
    if "正当防卫" in question or "罪" in question or "刑事" in question:
        return ["防卫过当如何认定？", "相关法条规定？", "量刑标准是什么？"]
    elif "盗窃" in question or "抢劫" in question or "偷" in question:
        return ["量刑标准是什么？", "累犯如何认定？", "自首对量刑的影响？"]
    elif "诈骗" in question:
        return ["立案标准是什么？", "合同诈骗与诈骗罪的区别？", "电信诈骗如何量刑？"]
    elif "故意伤害" in question:
        return ["故意伤害量刑标准？", "轻伤与重伤的界定？", "正当防卫与故意伤害的界限？"]
    elif "合同" in question or "买卖" in question or "违约" in question:
        return ["违约责任如何认定？", "损害赔偿标准？", "合同解除的条件？"]
    elif "劳动" in question or "工伤" in question or "工资" in question or "加班" in question:
        return ["劳动法相关规定？", "工伤认定标准？", "赔偿计算方式？"]
    elif "离婚" in question or "婚姻" in question or "继承" in question:
        return ["财产分割规定？", "抚养权归属标准？", "法律依据是什么？"]
    elif "行政" in question or "处罚" in question or "复议" in question:
        return ["行政复议流程？", "行政诉讼时效？", "相关法条规定？"]
    else:
        return ["相关法条有哪些？", "法律依据是什么？", "需要注意什么？"]


def get_chat_history_for_graph(messages: list[dict]) -> list[dict]:
    """Convert session messages to graph-compatible chat_history."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def render_copy_button(text: str, key: str):
    """Render a copy-to-clipboard button using a Streamlit component iframe."""
    escaped = html.escape(text)
    _html = (
        '<html><head><style>'
        '.cb-btn{background:#242b36;border:1px solid #2a3240;color:#8b8579;'
        'border-radius:4px;padding:2px 10px;font-size:12px;cursor:pointer;transition:all .2s}'
        '.cb-btn:hover{border-color:#c43a31;color:#e3d9c8}'
        '</style></head><body style="margin:0;padding:0">'
        '<button class="cb-btn" onclick="'
        "var t=document.getElementById('t').value;"
        'if(navigator.clipboard&&navigator.clipboard.writeText){'
        "navigator.clipboard.writeText(t).then(function(){"
        "this.textContent='已复制'"
        "}.bind(document.getElementById('b')))}else{"
        "var a=document.createElement('textarea');"
        "a.value=t;a.style.position='fixed';a.style.left='-9999px';"
        "document.body.appendChild(a);a.select();document.execCommand('copy');"
        "document.body.removeChild(a);document.getElementById('b').textContent='已复制'}"
        "setTimeout(function(){document.getElementById('b').textContent='复制'},2000)"
        '" id="b">复制</button>'
        '<textarea id="t" style="display:none">' + escaped + '</textarea>'
        '</body></html>'
    )
    components.html(_html, height=32)


# ═══════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("### ⚖️ 法律智能问答")
    st.markdown("全领域法律 · Agentic RAG")
    st.divider()

    if st.button("＋ 新对话", use_container_width=True):
        new_chat()
        st.rerun()

    st.divider()

    # ── Conversation list ──
    st.caption("📋 历史会话")
    # Sort by updated_at descending
    sorted_convs = sorted(
        st.session_state.conversations.items(),
        key=lambda x: x[1].get("updated_at", 0),
        reverse=True,
    )

    current_tid = st.session_state.thread_id
    for tid, conv in sorted_convs:
        title = conv.get("title", "新对话")
        msg_count = len(conv.get("messages", []))
        label = f"{'● ' if tid == current_tid else '  '}{title} ({msg_count // 2}轮)"

        if tid == current_tid:
            # Current conversation — show as highlighted text
            st.markdown(f"**{title}** · {msg_count // 2}轮")
        else:
            # Clickable to switch
            if st.button(label, key=f"conv_{tid}", use_container_width=True):
                switch_chat(tid)
                st.rerun()

        # Delete button (don't delete the only conversation)
        if len(st.session_state.conversations) > 1:
            col1, col2 = st.columns([10, 1])
            with col2:
                if st.button("🗑", key=f"del_{tid}", help=f"删除「{title}」"):
                    del st.session_state.conversations[tid]
                    if tid == current_tid:
                        # Switch to the most recent remaining conversation
                        remaining = [t for t in st.session_state.conversations if t != tid]
                        if remaining:
                            switch_chat(remaining[0])
                    st.rerun()

    st.divider()

    # Search within current conversation
    search_query = st.text_input(
        "🔍 搜索当前对话",
        placeholder="输入关键词...",
        key="search_input",
    )

    st.divider()

    # ── Knowledge Base Status ──
    st.caption("📚 知识库状态")
    try:
        from legal_agent.ingestion.manifest import load_manifest, get_manifest_summary
        manifest_path = str(resolve_path("data/kb_manifest.json"))
        manifest = load_manifest(manifest_path)
        if manifest.get("files"):
            summary = get_manifest_summary(manifest)
            st.caption(f"  {summary['total_laws']} 部法律 · {summary['total_articles']} 条")
            if summary.get("last_full_ingest"):
                st.caption(f"  更新: {summary['last_full_ingest'][:16].replace('T', ' ')}")
        else:
            st.caption("  ⚠ 未初始化")
    except Exception:
        st.caption("  —")

    # ── Scheduler Status ──
    if st.session_state.get("kb_scheduler"):
        from legal_agent.ingestion.scheduler import scheduler_status
        if scheduler_status.get("last_check"):
            st.caption(f"🔄 自动刷新 · {scheduler_status['total_checks']}次检查")
            if scheduler_status.get("last_changes"):
                st.caption(f"  ⚡ 最近变更: {len(scheduler_status['last_changes'])}个文件")

    st.caption(f"共 {len(st.session_state.conversations)} 个会话")

# ═══════════════════════════════════════════════════════════════
# Header
# ═══════════════════════════════════════════════════════════════

st.markdown("""
<div class="app-header">
    <h1>中国法律智能问答</h1>
    <div class="rule"></div>
    <p class="sub">全领域法律 &middot; Agentic RAG 智能检索</p>
</div>
""", unsafe_allow_html=True)

import legal_agent.agent.tools as agent_tools  # module ref — avoids from-import staleness


def _set_case_id(case_id: int) -> None:
    """Navigate to case detail page in one click.

    Called from button on_click callbacks. st.switch_page() inside a
    callback is the recommended Streamlit pattern for programmatic navigation.
    The session_state assignment ensures case_detail.py can read the target.
    """
    st.session_state.selected_case_id = case_id
    st.switch_page("pages/case_detail.py")


def render_case_stats_ui(case_stats: dict | None) -> None:
    """Render sentencing statistics as an expander with metric columns.

    Args:
        case_stats: Stats dict from compute_case_stats(), or None.
    """
    if not case_stats or not case_stats.get("total"):
        return
    with st.expander(f"📊 量刑统计 · 基于 {case_stats['total']} 个类案", expanded=False):
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("有期徒刑均值", f"{case_stats['mean_years']}年")
        with col2:
            st.metric("中位数", f"{case_stats['median_years']}年")
        with col3:
            st.metric("最低", f"{case_stats['min_years']}年")
        with col4:
            st.metric("最高", f"{case_stats['max_years']}年")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("实刑率", f"{case_stats['incarceration_rate']:.0%}")
        with col2:
            median_fine = case_stats.get("median_fine", 0)
            st.metric("罚金中位数", f"{median_fine:.0f}元" if median_fine else "无")
        with col3:
            st.metric("死刑率", f"{case_stats['death_penalty_rate']:.1%}")
        with col4:
            st.metric("无期徒刑率", f"{case_stats['life_imprisonment_rate']:.1%}")

        hint = case_stats.get("distribution_hint", "")
        if hint:
            st.caption(f"📈 {hint}")


# ═══════════════════════════════════════════════════════════════
# Welcome screen (shown when no messages exist)
# ═══════════════════════════════════════════════════════════════

if not st.session_state.messages and not search_query:
    st.markdown("""
    <div style="background: var(--slate); border: 1px solid var(--bdr); border-radius: 12px;
                padding: 1.8rem 2rem; margin: 1rem 0 2rem 0;
                border-left: 3px solid var(--verm);">
        <h3 style="color: var(--paper); margin: 0 0 0.6rem 0; font-size: 1.15rem;">
            ⚖️ 欢迎使用中国法律智能问答
        </h3>
        <p style="color: var(--aged); margin: 0; line-height: 1.7; font-size: 0.92rem;">
            基于 <strong style="color: var(--paper);">178 部中国法律</strong> 和 <strong style="color: var(--paper);">真实判例数据库</strong>，
            提供结构化的法律分析与条文检索。支持刑法、民法、行政法、商法等全领域法律问题。
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.caption("💡 试试这些问题：")

    welcome_examples = [
        "盗窃罪一般判几年",
        "正当防卫的构成要件是什么",
        "盗窃罪和抢劫罪有什么区别",
        "合同违约怎么赔偿",
        "工伤认定需要什么条件",
        "刑事拘留最长多久",
    ]
    selected = st.pills(
        "welcome_examples", options=welcome_examples,
        label_visibility="collapsed", key="welcome_pills",
    )
    if selected:
        st.session_state.pending_question = selected

    st.markdown("""<div style="margin-top: 2.5rem;"></div>""", unsafe_allow_html=True)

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
                        art = s.get("article_no", "")
                        crime = s.get("crime_name", "")
                        law_name = s.get("source", "")
                        law_cat = s.get("law_category", "")
                        law_type = s.get("law_type", "法律")
                        badge = "📜 " if law_type == "司法解释" else ""
                        label = f"**{badge}《{law_name}》**"
                        if art:
                            label += f" {art}"
                        if crime:
                            label += f" · {crime}"
                        if law_cat:
                            label += f"  [{law_cat}]"
                        if law_type == "司法解释":
                            label += " · 司法解释"
                        st.caption(f"{label} · 相关性 {score:.2f}")
                        st.caption(s.get("snippet", "")[:200])
                        st.divider()

            # ── Related case judgments (collapsed by default) ──
            related_cases = msg.get("related_cases", [])
            if related_cases:
                with st.expander(f"📋 相关真实判例 · {len(related_cases)} 条", expanded=True):
                    case_cols = st.columns(min(len(related_cases), 2))
                    for j, case in enumerate(related_cases):
                        with case_cols[j % 2]:
                            charge = case.get("accusation", "未知")
                            fact = case.get("fact_preview", "")[:120]
                            term = case.get("term", "")
                            fine = case.get("fine", 0)
                            # Build verdict badge
                            badges = []
                            if case.get("death"):
                                badges.append("死刑")
                            elif case.get("life"):
                                badges.append("无期")
                            elif term:
                                badges.append(term)
                            if fine:
                                badges.append(f"罚金{fine:.0f}元")
                            verdict = " · ".join(badges) if badges else "详见详情"

                            with st.container():
                                st.markdown(
                                    f'<div style="background:#1c212a;border:1px solid #2a3240;'
                                    f'border-radius:8px;padding:0.8rem;margin-bottom:0.5rem;">'
                                    f'<span style="color:#c43a31;font-weight:600;">{charge}</span>'
                                    f'<span style="color:#8b8579;font-size:0.85rem;"> · {verdict}</span>'
                                    f'<p style="color:#e3d9c8;font-size:0.9rem;margin-top:0.4rem;">{fact}</p>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                                st.button(
                                    "📄 查看详情",
                                    key=f"case_btn_{real_idx}_{j}",
                                    on_click=_set_case_id,
                                    args=(case["id"],),
                                )

            # ── Sentencing statistics (after case cards) ──
            case_stats = msg.get("case_stats")
            if case_stats:
                render_case_stats_ui(case_stats)

            # ── Suggested follow-up questions (last assistant message only) ──
            is_last = (real_idx == len(st.session_state.messages) - 1)
            if is_last and not search_query:
                # Use cached suggestions or generate new
                if "suggestions" not in msg:
                    msg["suggestions"] = generate_suggestions(
                        question=st.session_state.messages[real_idx - 1]["content"] if real_idx > 0 else "",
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

# ── Handle pending case detail redirect ──────────────────
# st.switch_page() must be called at the top level (outside any container)
# because nested containers can swallow the RerunException it raises.
if st.session_state.get("selected_case_id"):
    st.switch_page("pages/case_detail.py")

# ═══════════════════════════════════════════════════════════════
# Chat Input & Streaming
# ═══════════════════════════════════════════════════════════════

def build_sources_from_docs(documents: list) -> list[dict]:
    """Build sources list from reranked documents."""
    sources = []
    seen_articles = set()
    for doc in documents:
        art = doc.metadata.get("article_no", "")
        page = doc.metadata.get("page", "?")
        key = art or page
        if key not in seen_articles:
            seen_articles.add(key)
            sources.append({
                "source": doc.metadata.get("law_name") or doc.metadata.get("source", "法律"),
                "page": page,
                "article_no": art,
                "law_category": doc.metadata.get("law_category", ""),
                "crime_name": doc.metadata.get("crime_name", ""),
                "law_type": doc.metadata.get("law_type", "法律"),
                "snippet": doc.page_content[:200],
                "rerank_score": doc.metadata.get("rerank_score"),
            })
    return sources




# Check for pending question from suggestion pills
question = st.session_state.pop("pending_question", None)
# Always render the chat input widget — even when processing a pending
# question from a suggestion pill, so the input never disappears.
user_input = st.chat_input("输入法律问题，支持追问...")
if user_input:
    question = user_input  # direct user input takes priority over pending

if question:
    # Add user message
    st.session_state._msg_dirty = True
    st.session_state.messages.append({"role": "user", "content": question})
    _save_current()

    with st.chat_message("user", avatar=USER_SVG):
        st.markdown(question)

    with st.chat_message("assistant", avatar=GAVEL_SVG):
        try:
            t0 = time.time()
            related_cases: list[dict] = []
            pipeline_state: dict = {}
            case_stats = None

            # Build chat_history from previous messages (exclude current user msg)
            chat_history = get_chat_history_for_graph(st.session_state.messages[:-1])

            # ── Cache check (L0 → L1 cascade) ──
            cache_key = question.strip()
            cache_entry = None
            cache_source = None  # "l0" | "l1" | None
            is_cache_hit = False
            CACHE_TTL = 300  # 5 minutes

            # L0: in-memory session cache (~0ms)
            cache_entry = st.session_state.qa_cache.get(cache_key)

            # L1: Redis persistent cache (~1ms)
            if not cache_entry:
                try:
                    from legal_agent.cache.redis_cache import cache
                    cached = cache.get_full(question)
                    if cached and (time.time() - cached.get("ts", 0) < CACHE_TTL):
                        cache_entry = cached
                        cache_source = "l1"
                        # Promote to L0
                        st.session_state.qa_cache[cache_key] = cached
                except Exception:
                    pass

            if cache_entry and cache_source is None:
                cache_source = "l0"

            if cache_entry and (time.time() - cache_entry.get("ts", 0) < CACHE_TTL):
                # Cache hit — replay saved result
                is_cache_hit = True
                full_answer = cache_entry["answer"]
                sources = cache_entry["sources"]
                suggestions = cache_entry.get("suggestions", [])
                st.markdown(full_answer)
                elapsed = 0
                label = {"l0": "⚡ 缓存命中 (L0)", "l1": "💾 缓存命中 (Redis)"}.get(cache_source, "⚡ 缓存命中")
                st.caption(label)
            else:
                # ── Step 1: Pipeline (route + retrieve + agent loop) ──
                pipeline_state = {"query": question, "chat_history": chat_history}

                with st.spinner("分析中..."):
                    pipeline_state = pipeline_graph.invoke(pipeline_state)

                # Check if blocked by input guard
                if pipeline_state.get("blocked"):
                    full_answer = pipeline_state["answer"]
                    sources = []
                    suggestions = []
                    st.markdown(full_answer)
                    st.caption(f"🚫 {pipeline_state.get('block_reason', '')}")
                    elapsed = time.time() - t0
                else:
                    # Route label
                    route = pipeline_state.get("route", "simple")
                    route_method = pipeline_state.get("route_method", "")
                    route_label = "🔍 深度分析" if route == "complex" else "📖 快速查询"
                    if route_method:
                        route_label += f" · {route_method}"

                    # Agent loop stats (complex path only)
                    if route == "complex":
                        attempt = pipeline_state.get("attempt", 0)
                        assess_reason = pipeline_state.get("assess_reason", "")
                        agent_info = f"Agent 检索 {attempt} 轮"
                        if assess_reason:
                            agent_info += f" · {assess_reason[:60]}"
                        st.caption(agent_info)

                    # Get docs for generation
                    docs = pipeline_state.get("accumulated_docs") or pipeline_state.get("reranked_docs", [])

                    # ── Honesty guard: if retrieval exhausted without sufficient docs, warn user ──
                    is_forced = pipeline_state.get("force_generated", False)
                    assess_reason = pipeline_state.get("assess_reason", "")

                    if is_forced:
                        st.warning(
                            "⚠️ 当前知识库信息不足以完整回答此问题。"
                            "以下回答仅基于现有法条，建议咨询专业律师获取更全面的法律意见。"
                        )
                        if assess_reason:
                            st.caption(f"评估详情：{assess_reason[:120]}")

                    # ── Step 2: Stream LLM answer (with case context) ──
                    case_context = pipeline_state.get("case_context", "")

                    # Inject honesty directive when retrieval was insufficient
                    effective_question = question
                    if is_forced:
                        effective_question = (
                            "⚠️ 重要提示：当前检索到的法律条文不足以完整回答以下问题。"
                            "请基于现有上下文给出你能确认的部分，对于无法确认的内容，"
                            "请明确标注「当前知识库中未找到直接依据」，不要推测或编造法条。\n\n"
                            f"用户原问题：{question}"
                        )

                    token_stream = agent_tools._answer_generator.generate_stream(
                        effective_question, docs, chat_history=chat_history,
                        case_context=case_context,
                        is_simple=(route == "simple"),
                    )
                    full_answer = st.write_stream(token_stream)

                    # ── Step 3: Self-reflect (complex only, or if configured) ──
                    if route == "complex" or settings.self_reflect_on_simple:
                        from legal_agent.agent.tools import self_reflect
                        reflect_state = {"query": question, "answer": full_answer,
                                         "reranked_docs": docs, "accumulated_docs": docs}
                        reflect_state = self_reflect(reflect_state)
                        if not reflect_state.get("reflection_passed"):
                            st.caption(f"⚠️ 自省校验: {reflect_state.get('reflection_feedback', '')[:80]}")

                    # ── Step 4: Output guard (disclaimers, citation checks) ──
                    from legal_agent.agent.tools import output_guard
                    guard_state = output_guard({"query": question, "answer": full_answer,
                                                "reranked_docs": docs, "blocked": False})
                    full_answer = guard_state.get("answer", full_answer)
                    guard_checks = guard_state.get("guardrail_checks", [])

                    # Display answers with guard modifications applied
                    if guard_checks:
                        # Re-render if guard modified the answer
                        pass  # full_answer already updated

                    # Route label shown above answer
                    st.caption(route_label)

                    # ── Step 5: Build sources ──
                    sources = build_sources_from_docs(docs)

                # ── Cache the result (L0 + L1) ──
                if not pipeline_state.get("blocked"):
                    l0_entry = {
                        "answer": full_answer,
                        "sources": sources,
                        "ts": time.time(),
                    }
                    # L0: in-memory (evict oldest if > 50)
                    if len(st.session_state.qa_cache) >= 50:
                        oldest = min(st.session_state.qa_cache.items(), key=lambda x: x[1].get("ts", 0))
                        del st.session_state.qa_cache[oldest[0]]
                    st.session_state.qa_cache[cache_key] = l0_entry
                    # L1: Redis (suggestions will be backfilled below)
                    try:
                        from legal_agent.cache.redis_cache import cache
                        cache.set_full(question, full_answer, sources, [])
                    except Exception:
                        pass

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
                            art = s.get("article_no", "")
                            crime = s.get("crime_name", "")
                            law_name = s.get("source", "")
                            law_cat = s.get("law_category", "")
                            law_type = s.get("law_type", "法律")
                            badge = "📜 " if law_type == "司法解释" else ""
                            label = f"{badge}《{law_name}》"
                            if art:
                                label += f" {art}"
                            if crime:
                                label += f" · {crime}"
                            if law_cat:
                                label += f"  [{law_cat}]"
                            if law_type == "司法解释":
                                label += " · 司法解释"
                            st.metric(
                                label,
                                f"{s.get('rerank_score', 0):.2f}",
                            )
                            st.caption(s.get("snippet", "")[:200])

            # ── Related Cases (pipeline path only) ──
            if not is_cache_hit:
                related_cases_raw = pipeline_state.get("related_cases", [])
                related_cases = agent_tools._case_retriever.format_for_ui(related_cases_raw) if related_cases_raw else []
                if related_cases:
                    with st.expander(f"📋 相关真实判例 · {len(related_cases)} 条", expanded=True):
                        case_cols = st.columns(min(len(related_cases), 2))
                        for j, case in enumerate(related_cases):
                            with case_cols[j % 2]:
                                charge = case.get("accusation", "未知")
                                fact = case.get("fact_preview", "")[:120]
                                term = case.get("term", "")
                                fine = case.get("fine", 0)
                                badges = []
                                if case.get("death"): badges.append("死刑")
                                elif case.get("life"): badges.append("无期")
                                elif term: badges.append(term)
                                if fine: badges.append(f"罚金{fine:.0f}元")
                                verdict = " · ".join(badges) if badges else "详见详情"
                                st.markdown(
                                    f'<div style="background:#1c212a;border:1px solid #2a3240;'
                                    f'border-radius:8px;padding:0.8rem;margin-bottom:0.5rem;">'
                                    f'<span style="color:#c43a31;font-weight:600;">{charge}</span>'
                                    f'<span style="color:#8b8579;font-size:0.85rem;"> · {verdict}</span>'
                                    f'<p style="color:#e3d9c8;font-size:0.9rem;margin-top:0.4rem;">{fact}</p>'
                                    f'</div>',
                                    unsafe_allow_html=True,
                                )
                                st.button(
                                    "📄 查看详情",
                                    key=f"case_btn_{real_idx}_{j}",
                                    on_click=_set_case_id,
                                    args=(case["id"],),
                                )

                # ── Sentencing statistics (P0.3) ──
                case_stats = pipeline_state.get("case_stats")
                if case_stats:
                    render_case_stats_ui(case_stats)

            # ── Suggested questions ──
            if not is_cache_hit:
                # Fresh generation — get inline suggestions from streaming
                suggestions = generate_suggestions(question)
                # Store suggestions in L0 + L1 cache
                if cache_key in st.session_state.qa_cache:
                    st.session_state.qa_cache[cache_key]["suggestions"] = suggestions
                try:
                    from legal_agent.cache.redis_cache import cache
                    # Re-write to Redis with suggestions included
                    if cache_entry or not pipeline_state.get("blocked"):
                        cache.set_full(question, full_answer, sources, suggestions)
                except Exception:
                    pass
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

            # ── Update chat_history for next turn ──
            chat_history.append({"role": "user", "content": question})
            chat_history.append({"role": "assistant", "content": full_answer})

            # ── Save message ──
            new_msg = {
                "role": "assistant",
                "content": full_answer,
                "sources": sources,
                "suggestions": suggestions,
                "related_cases": related_cases,
                "case_stats": pipeline_state.get("case_stats"),
            }

            fb_val = st.session_state.get(f"fb_{real_idx}")
            if fb_val is not None:
                new_msg["feedback"] = fb_val

            st.session_state._msg_dirty = True
            st.session_state.messages.append(new_msg)
            _save_current()

        except Exception as e:
            st.error(f"查询失败：{e}")
            import traceback
            with st.expander("错误详情"):
                st.code(traceback.format_exc())
