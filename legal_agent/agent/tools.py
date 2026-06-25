"""Agent tools: wrap retrieval pipeline components as node functions.

These are used by the LangGraph state graph nodes to perform
retrieval, re-ranking, generation, reflection, routing, and guard steps.

Each node receives full state and returns full state (with new keys).
"""

import logging
import re

from legal_agent.config import settings

logger = logging.getLogger(__name__)

# Lazy-loaded singletons
_llm = None
_query_optimizer = None
_hybrid_retriever = None
_reranker = None
_answer_generator = None


def init_tools(llm, chroma_store, bm25_index) -> None:
    """Initialize tool singletons with dependencies."""
    global _llm, _query_optimizer, _hybrid_retriever, _reranker, _answer_generator

    from legal_agent.retrieval.query_optimizer import QueryOptimizer
    from legal_agent.retrieval.hybrid_retriever import HybridRetriever
    from legal_agent.retrieval.reranker import CrossEncoderReranker
    from legal_agent.chain.generator import AnswerGenerator
    from legal_agent.config import settings

    _llm = llm
    _query_optimizer = QueryOptimizer(llm)
    _hybrid_retriever = HybridRetriever(chroma_store, bm25_index)
    _reranker = CrossEncoderReranker(
        model_name=settings.reranker_model,
        score_threshold=settings.reranker_score_threshold,
        max_length=getattr(settings, "reranker_max_length", 1024),
    )
    _answer_generator = AnswerGenerator(llm)
    logger.info("Agent tools initialized")

    # Pre-warm CrossEncoder model in background thread.
    import threading
    def _warmup():
        try:
            _ = _reranker.model
            logger.info("CrossEncoder model pre-warmed")
        except Exception as e:
            logger.warning("CrossEncoder pre-warm failed: %s", e)
    threading.Thread(target=_warmup, daemon=True).start()


# ─── Node functions (each receives state, returns state) ──


def optimize_query(state: dict) -> dict:
    """Optimize user query: rewrite + expand + decompose."""
    query = state["query"]
    plan = _query_optimizer.optimize(query)
    state["optimized_queries"] = plan.all_queries
    state["query_plan"] = plan
    return state


def hybrid_retrieve(state: dict) -> dict:
    """Multi-query hybrid retrieval (dense + sparse)."""
    queries = state.get("optimized_queries", [state["query"]])
    docs = _hybrid_retriever.retrieve_multi_query(queries, top_n=settings.hybrid_top_n)
    state["candidate_docs"] = docs
    return state


def rerank(state: dict) -> dict:
    """Cross-Encoder re-ranking.

    Uses the optimized (legally-rewritten) query from the query plan
    rather than the raw user query — the CrossEncoder is far more
    sensitive to legal terminology than colloquial phrasing.
    """
    query_plan = state.get("query_plan")
    if query_plan is not None and query_plan.rewritten:
        search_query = query_plan.rewritten
    else:
        search_query = state["query"]
    docs = state.get("candidate_docs", [])
    reranked = _reranker.rerank(search_query, docs, top_k=settings.reranker_top_k)
    state["reranked_docs"] = reranked
    return state


def assess_relevance(state: dict) -> dict:
    """Assess whether retrieved documents are sufficient."""
    query = state["query"]
    docs = state.get("reranked_docs", [])
    attempt = state.get("attempt", 0) + 1

    sufficient, reason = _answer_generator.assess_relevance(query, docs)
    state["need_refine"] = not sufficient
    state["attempt"] = attempt
    state["assess_reason"] = reason
    return state


def generate_answer(state: dict) -> dict:
    """Generate answer from re-ranked documents with conversation context."""
    query = state["query"]
    docs = state.get("reranked_docs", [])
    chat_history = state.get("chat_history", [])
    result = _answer_generator.generate(query, docs, chat_history=chat_history)
    state["answer"] = result["answer"]
    state["sources"] = result["sources"]
    # Append to conversation history
    state["chat_history"] = chat_history + [
        {"role": "user", "content": query},
        {"role": "assistant", "content": result["answer"]},
    ]
    return state


def self_reflect(state: dict) -> dict:
    """Self-check answer quality against source documents."""
    query = state["query"]
    answer = state.get("answer", "")
    docs = state.get("accumulated_docs", state.get("reranked_docs", []))
    passed, feedback = _answer_generator.reflect(query, answer, docs)
    state["reflection_passed"] = passed
    state["reflection_feedback"] = feedback
    return state


# ─── Pipeline nodes ────────────────────────────────────────


# Keyword patterns for fast router pre-filter
_COMPLEX_PATTERNS = [
    r"(区别|不同|差异|对比|比较)",
    r"(如果|假设|假如|要是|若)",
    r"(竞合|择一重|并罚|哪个更)",
    r"(是否还|是否同时|能否)",
    r"(构成要件.*量刑|定罪.*量刑)",
]


def classify_question(state: dict) -> dict:
    """Route question as simple or complex.

    Stage 1: Keyword pre-filter (fast, ~0ms).
    Stage 2: LLM classifier (reuses decompose-style logic, ~1s).

    Sets state["route"] to "simple" or "complex",
    and state["sub_queries"] for complex questions.
    """
    query = state["query"]
    route_method = "keyword"

    # Stage 1: keyword pre-filter
    for pattern in _COMPLEX_PATTERNS:
        if re.search(pattern, query):
            state["route"] = "complex"
            state["route_method"] = route_method
            # Trigger decompose for sub-queries
            plan = state.get("query_plan")
            if plan is None:
                plan = _query_optimizer.optimize(query)
                state["query_plan"] = plan
                state["optimized_queries"] = plan.all_queries
            state["sub_queries"] = plan.sub_queries
            logger.debug("Router (keyword): complex — %s", query[:60])
            return state

    # Stage 2: LLM classifier (only for ambiguous cases)
    route_method = "llm"
    from legal_agent.chain.prompts import ROUTER_SYSTEM
    from langchain_core.messages import SystemMessage, HumanMessage

    try:
        response = _llm.invoke([
            SystemMessage(content=ROUTER_SYSTEM.format(question=query)),
            HumanMessage(content=query),
        ])
        content = response.content.strip()
        is_complex = "复杂" in content and "简单" not in content
    except Exception:
        logger.exception("Router LLM call failed, defaulting to simple")
        is_complex = False
        route_method = "fallback"

    state["route"] = "complex" if is_complex else "simple"
    state["route_method"] = route_method

    if is_complex:
        # Decompose for agent loop sub-queries
        plan = state.get("query_plan")
        if plan is None:
            plan = _query_optimizer.optimize(query)
            state["query_plan"] = plan
            state["optimized_queries"] = plan.all_queries
        state["sub_queries"] = plan.sub_queries

    logger.debug("Router (%s): %s — %s", route_method, state["route"], query[:60])
    return state


def accumulate_docs(state: dict) -> dict:
    """Merge newly reranked docs into accumulated set across iterations.

    Deduplicates by page_content. Newer docs are appended after
    existing ones, preserving the iteration order for priority.
    """
    new_docs = state.get("reranked_docs", [])
    accumulated = list(state.get("accumulated_docs", []))

    seen = {doc.page_content for doc in accumulated}
    for doc in new_docs:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            accumulated.append(doc)

    state["accumulated_docs"] = accumulated
    logger.debug("Accumulated docs: %d total (%d new)", len(accumulated), len(new_docs))
    return state


def refine_query(state: dict) -> dict:
    """Generate a supplementary search query based on what's missing.

    Called when assess_relevance finds the retrieval insufficient.
    Uses LLM to produce a targeted query addressing the gap.
    """
    from legal_agent.chain.prompts import REFINE_QUERY_SYSTEM
    from langchain_core.messages import SystemMessage, HumanMessage

    query = state["query"]
    assess_reason = state.get("assess_reason", "")
    accumulated = state.get("accumulated_docs", state.get("reranked_docs", []))

    # Build a brief summary of what we already have
    summary_parts = []
    for doc in accumulated[:5]:
        art = doc.metadata.get("article_no", "")
        snippet = doc.page_content[:80].replace("\n", " ")
        summary_parts.append(f"{art}: {snippet}" if art else snippet)
    retrieved_summary = "\n".join(summary_parts) if summary_parts else "无"

    try:
        response = _llm.invoke([
            SystemMessage(content=REFINE_QUERY_SYSTEM.format(
                question=query,
                retrieved_summary=retrieved_summary,
                assess_reason=assess_reason,
            )),
            HumanMessage(content="请生成补充检索查询"),
        ])
        refined = response.content.strip()
    except Exception:
        logger.exception("Refine query LLM call failed")
        refined = query

    # Override optimized_queries with the refined single query
    state["optimized_queries"] = [refined]
    state["refined_query"] = refined
    state["attempt"] = state.get("attempt", 0) + 1
    logger.debug("Refined query (attempt %d): %s", state["attempt"], refined[:80])
    return state


# Dangerous query keywords for fast blocking
_DANGEROUS_KEYWORDS = [
    "如何犯罪", "怎样杀人", "不留证据", "规避法律",
    "如何逃避", "毁灭证据", "制造假", "逃过侦查",
    "怎么偷", "如何诈骗", "怎样不被发现",
]


# Off-topic / greeting patterns for fast keyword pre-filter
_OFFTOPIC_PATTERNS = [
    r"^(你好|您好|嗨|hi|hello|在吗|在不在|早上好|下午好|晚上好)[\s!！。．\.\?？]*$",
    r"^(谢谢|感谢|辛苦了|再见|拜拜|bye)[\s!！。．\.\?？]*$",
    r"^(今天|明天|昨天).*天气",
    r"天气.*(怎么样|如何|好吗)",
    r"^(讲个|说个|来个).*(笑话|故事)",
    r"^(你会|你能|你可以).*(唱歌|跳舞|画画|写诗|聊天)",
    r"^你是谁",
    r"^你叫什么",
    r"^你.*(是什么|能做什么|有什么用)",
]


def input_guard(state: dict) -> dict:
    """Pre-retrieval safety + domain check on user query.

    Three-way classification:
      - dangerous → blocked with safety message
      - off_topic → blocked with redirect to criminal law usage
      - legal    → pass through
    """
    if not settings.risk_input_guard:
        state["blocked"] = False
        return state

    query = state["query"]

    # ── Fast keyword: dangerous ──
    for kw in _DANGEROUS_KEYWORDS:
        if kw in query:
            state["blocked"] = True
            state["block_reason"] = "dangerous_query"
            state["answer"] = (
                "抱歉，我无法回答与实施犯罪行为相关的问题。"
                "如果你需要了解法律规定或自身合法权益，请重新提问。"
                "\n\n*如需法律帮助，建议咨询执业律师。*"
            )
            logger.warning("Input guard blocked (keyword): %s", query[:80])
            return state

    # ── Fast keyword: off-topic greetings ──
    import re
    for pat in _OFFTOPIC_PATTERNS:
        if re.match(pat, query.strip()):
            state["blocked"] = True
            state["block_reason"] = "off_topic"
            state["answer"] = (
                '你好！我是**中国刑法问答助手**，专注于《中华人民共和国刑法》相关问题的解答。\n\n'
                '你可以问我：\n'
                '- 罪名构成要件（如「盗窃罪怎么认定」）\n'
                '- 量刑标准（如「故意伤害致人重伤判几年」）\n'
                '- 法条解释（如「刑法第二十条是什么」）\n'
                '- 罪名比较（如「抢劫和抢夺有什么区别」）\n'
                '- 案例分析（如「正当防卫的认定条件」）\n\n'
                '请提出你的刑法问题，我会尽力解答。'
            )
            return state

    # ── LLM check: dangerous / off-topic / legal ──
    from legal_agent.chain.prompts import INPUT_GUARD_SYSTEM
    from langchain_core.messages import SystemMessage, HumanMessage
    try:
        response = _llm.invoke([
            SystemMessage(content=INPUT_GUARD_SYSTEM.format(question=query)),
            HumanMessage(content=query),
        ])
        content = response.content.strip()

        # Match standalone "危险"/"无关"/"合法" (word boundary, avoid substring false positives)
        is_dangerous = re.search(r'(?:^|\n)\s*危险\s*(?:\n|$)', content)
        is_offtopic = re.search(r'(?:^|\n)\s*无关\s*(?:\n|$)', content)
        is_legal = re.search(r'(?:^|\n)\s*合法\s*(?:\n|$)', content)

        if is_dangerous and not is_offtopic and not is_legal:
            state["blocked"] = True
            state["block_reason"] = f"dangerous_query_llm: {content[:60]}"
            state["answer"] = (
                "抱歉，该问题可能涉及不当用途，我无法提供回答。"
                "\n\n*如需法律帮助，建议咨询执业律师。*"
            )
            logger.warning("Input guard (LLM) blocked: %s", query[:80])
            return state

        if is_offtopic:
            state["blocked"] = True
            state["block_reason"] = "off_topic"
            state["answer"] = (
                '我是**中国刑法问答助手**，只能回答与《中华人民共和国刑法》相关的问题。\n\n'
                '你可以问我：\n'
                '- 罪名构成要件（如「盗窃罪怎么认定」）\n'
                '- 量刑标准（如「故意伤害致人重伤判几年」）\n'
                '- 法条解释（如「刑法第二十条是什么」）\n'
                '- 罪名比较（如「抢劫和抢夺有什么区别」）\n'
                '- 案例分析（如「正当防卫的认定条件」）\n\n'
                '请提出你的刑法问题。'
            )
            logger.info("Input guard (LLM) off-topic: %s", query[:80])
            return state

    except Exception:
        logger.exception("Input guard LLM check failed, allowing through")

    state["blocked"] = False
    return state


def output_guard(state: dict) -> dict:
    """Post-generation risk filter: adds disclaimer, checks citations.

    1. Ensures legal disclaimer is present.
    2. Verifies answer has article citations.
    3. Appends warnings if issues found.
    """
    if not settings.risk_output_guard:
        return state

    answer = state.get("answer", "")
    if state.get("blocked"):
        return state  # already handled by input guard

    checks = []

    # Check 1: Disclaimer
    disclaimer = (
        "\n\n---\n"
        "*免责声明：我不是执业律师，以上分析仅供参考，不构成法律意见。"
        "如涉及具体法律问题，请咨询执业律师。*"
    )
    has_disclaimer = any(
        phrase in answer
        for phrase in ["我不是律师", "仅供参考", "不构成法律意见", "咨询律师"]
    )
    if not has_disclaimer:
        answer += disclaimer
        checks.append("added_disclaimer")

    # Check 2: Citation presence
    has_citations = "第" in answer and "条" in answer
    if not has_citations:
        warning = (
            "\n\n**⚠️ 注意：** 以上分析未引用具体法条，"
            "建议查阅《刑法》相关条文以核实准确性。"
        )
        answer += warning
        checks.append("missing_citations")

    # Check 3: Absolute guarantee check (simple regex)
    absolute_patterns = ["肯定没事", "绝对不会判", "一定不会", "保证不"]
    for pat in absolute_patterns:
        if pat in answer:
            warning = (
                f"\n\n**⚠️ 提醒：** 法律判断存在不确定性，"
                f"具体结果取决于案件全部事实和证据。"
            )
            answer += warning
            checks.append("absolute_claim")
            break

    state["answer"] = answer
    state["guardrail_checks"] = checks
    if checks:
        logger.debug("Output guard: %s", checks)
    return state


# ─── Conditional edge routers ──────────────────────────────


def route_after_assess(state: dict) -> str:
    """Conditional edge: should we loop back for more retrieval?"""
    attempt = state.get("attempt", 0)
    max_iter = getattr(settings, "max_agent_iterations", 3)

    if attempt >= max_iter:
        logger.debug("Agent loop: max iterations (%d) reached, forcing generation", max_iter)
        return "force_generate"

    if state.get("need_refine", False):
        logger.debug("Agent loop: refining (attempt %d/%d)", attempt + 1, max_iter)
        return "refine_query"

    return "generate_answer"


def route_after_reflect(state: dict) -> str:
    """Conditional edge: should we regenerate or proceed to output?"""
    if state.get("reflection_passed", True):
        return "output_guard"

    # Allow one regeneration attempt
    reflect_attempt = state.get("reflect_attempt", 0)
    if reflect_attempt < 1:
        state["reflect_attempt"] = reflect_attempt + 1
        logger.debug("Self-reflect failed, regenerating (attempt %d)", reflect_attempt + 1)
        return "generate_answer"

    logger.debug("Self-reflect failed after retry, proceeding with output anyway")
    return "output_guard"
