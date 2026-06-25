"""Case detail page — accessible via Streamlit multi-page navigation.

Shows complete criminal case judgment details from the local SQLite database.
"""

import streamlit as st
import json

# ── Page config (must be first Streamlit call) ──────────
st.set_page_config(
    page_title="案件详情 - 刑法智能助手",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS (dark theme, matching main app) ──────────
st.markdown(
    """
<style>
    .stApp {
        background-color: #14181f;
        color: #e3d9c8;
    }
    .case-header {
        border-left: 4px solid #c43a31;
        padding-left: 1rem;
        margin-bottom: 1.5rem;
    }
    .case-section {
        background: #1c212a;
        border: 1px solid #2a3240;
        border-radius: 8px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .case-label {
        color: #8b8579;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .case-value {
        color: #e3d9c8;
        font-size: 1rem;
        margin-bottom: 0.5rem;
    }
    .verdict-badge {
        display: inline-block;
        background: #c43a31;
        color: #fff;
        padding: 0.15rem 0.6rem;
        border-radius: 4px;
        font-size: 0.85rem;
        margin-right: 0.5rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ── Load case ───────────────────────────────────────────
def load_case() -> dict | None:
    """Get the case to display from session state or query params."""
    case_id = st.session_state.get("selected_case_id")

    # Also check query params for direct URL access
    if not case_id:
        qp = st.query_params.get("case_id")
        if qp:
            try:
                case_id = int(qp)
            except (ValueError, TypeError):
                pass

    if not case_id:
        return None

    from legal_agent.case_db.schema import get_case_by_id
    return get_case_by_id(case_id)


# ── Render ──────────────────────────────────────────────
case = load_case()

# ── Back button ──
col_back, _ = st.columns([1, 5])
with col_back:
    if st.button("← 返回问答", use_container_width=True):
        st.session_state.selected_case_id = None
        st.switch_page("app.py")

if not case:
    st.info("未找到案件信息。请从法律问答页面点击判例进入。")
    st.stop()

# ── Header ──────────────────────────────────────────────
charge = case.get("accusation", "未知罪名")
articles = case.get("relevant_articles", [])
if isinstance(articles, str):
    try:
        articles = json.loads(articles)
    except (json.JSONDecodeError, TypeError):
        articles = []

article_str = "、".join(f"第{a}条" for a in articles) if articles else ""

st.markdown(
    f'<div class="case-header">'
    f'<h1 style="color:#e3d9c8; margin-bottom:0.3rem;">📋 {charge}</h1>'
    f'<p style="color:#8b8579;">适用法条：{article_str or "无"}</p>'
    f"</div>",
    unsafe_allow_html=True,
)

# ── Verdict summary ─────────────────────────────────────
imprisonment = case.get("imprisonment_months", 0)
death = case.get("death_penalty", 0)
life = case.get("life_imprisonment", 0)
fine = case.get("fine_amount", 0)

st.markdown("### 判决结果")

cols = st.columns(4)
with cols[0]:
    if death:
        st.metric("死刑", "是")
    elif life:
        st.metric("无期徒刑", "是")
    else:
        years = imprisonment // 12
        months = imprisonment % 12
        if years and months:
            label = f"{years}年{months}个月"
        elif years:
            label = f"{years}年"
        elif months:
            label = f"{months}个月"
        else:
            label = "无监禁刑"
        st.metric("刑期", label)
with cols[1]:
    st.metric("罚金", f"{fine:.0f}元" if fine > 0 else "无")
with cols[2]:
    st.metric("死刑", "是" if death else "否")
with cols[3]:
    st.metric("无期徒刑", "是" if life else "否")

# ── Case facts ───────────────────────────────────────────
st.markdown("### 案件事实")
with st.container():
    st.markdown(
        f'<div class="case-section">{case.get("fact", "无事实描述")}</div>',
        unsafe_allow_html=True,
    )

# ── Defendants ───────────────────────────────────────────
criminals = case.get("criminals", [])
if isinstance(criminals, str):
    try:
        criminals = json.loads(criminals)
    except (json.JSONDecodeError, TypeError):
        criminals = []

if criminals:
    st.markdown("### 被告人")
    st.write("、".join(str(c) for c in criminals))

# ── Applicable articles ──────────────────────────────────
if articles:
    st.markdown("### 适用法条")
    for art in articles:
        st.markdown(f"- 《中华人民共和国刑法》**第{art}条**")

# ── Data source ──────────────────────────────────────────
st.divider()
st.caption(f"数据来源: {case.get('source_note', 'CAIL2018')} | 案件ID: {case.get('id', '?')}")
st.caption("*判例仅供参考，具体案件处理请咨询执业律师。*")
