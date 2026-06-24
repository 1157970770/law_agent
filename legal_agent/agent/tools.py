"""Agent tools: wrap retrieval pipeline components as node functions.

These are used by the LangGraph state graph nodes to perform
retrieval, re-ranking, generation, and reflection steps.

Each node receives full state and returns full state (with new keys).
"""

import logging

from legal_agent.config import settings

logger = logging.getLogger(__name__)

# Lazy-loaded singletons
_query_optimizer = None
_hybrid_retriever = None
_reranker = None
_answer_generator = None


def init_tools(llm, chroma_store, bm25_index) -> None:
    """Initialize tool singletons with dependencies."""
    global _query_optimizer, _hybrid_retriever, _reranker, _answer_generator

    from legal_agent.retrieval.query_optimizer import QueryOptimizer
    from legal_agent.retrieval.hybrid_retriever import HybridRetriever
    from legal_agent.retrieval.reranker import CrossEncoderReranker
    from legal_agent.chain.generator import AnswerGenerator
    from legal_agent.config import settings

    _query_optimizer = QueryOptimizer(llm)
    _hybrid_retriever = HybridRetriever(chroma_store, bm25_index)
    _reranker = CrossEncoderReranker(
        model_name=settings.reranker_model,
        score_threshold=settings.reranker_score_threshold,
    )
    _answer_generator = AnswerGenerator(llm)
    logger.info("Agent tools initialized")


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
    """Cross-Encoder re-ranking."""
    query = state["query"]
    docs = state.get("candidate_docs", [])
    reranked = _reranker.rerank(query, docs, top_k=settings.reranker_top_k)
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
    docs = state.get("reranked_docs", [])
    passed, feedback = _answer_generator.reflect(query, answer, docs)
    state["reflection_passed"] = passed
    state["reflection_feedback"] = feedback
    return state
