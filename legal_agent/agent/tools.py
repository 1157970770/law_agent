"""Agent tools: wrap retrieval pipeline components as tool functions.

These are used by the LangGraph state graph nodes to perform
retrieval, re-ranking, generation, and reflection steps.
"""

import logging
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# Lazy-loaded singletons
_query_optimizer = None
_hybrid_retriever = None
_reranker = None
_answer_generator = None


def init_tools(
    llm,
    chroma_store,
    bm25_index,
) -> None:
    """Initialize tool singletons with dependencies.

    Args:
        llm: DeepSeek Chat or other LLM instance.
        chroma_store: Chroma vector store.
        bm25_index: BM25Index instance.
    """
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


# ─── Tool functions ─────────────────────────────────


def optimize_query(state: dict) -> dict:
    """Node: optimize user query (rewrite + expand + decompose)."""
    query = state["query"]
    plan = _query_optimizer.optimize(query)
    return {
        "optimized_queries": plan.all_queries,
        "query_plan": plan,
    }


def hybrid_retrieve(state: dict) -> dict:
    """Node: multi-query hybrid retrieval."""
    queries = state.get("optimized_queries", [state["query"]])
    docs = _hybrid_retriever.retrieve_multi_query(queries)
    return {"candidate_docs": docs}


def rerank(state: dict) -> dict:
    """Node: Cross-Encoder re-ranking."""
    query = state["query"]
    docs = state.get("candidate_docs", [])
    reranked = _reranker.rerank(query, docs)
    return {"reranked_docs": reranked}


def assess_relevance(state: dict) -> dict:
    """Node: assess whether retrieved documents are sufficient."""
    query = state["query"]
    docs = state.get("reranked_docs", [])
    attempt = state.get("attempt", 0) + 1

    sufficient, reason = _answer_generator.assess_relevance(query, docs)
    return {
        "need_refine": not sufficient,
        "attempt": attempt,
        "assess_reason": reason,
    }


def generate_answer(state: dict) -> dict:
    """Node: generate answer from re-ranked documents."""
    query = state["query"]
    docs = state.get("reranked_docs", [])
    result = _answer_generator.generate(query, docs)
    return {"answer": result["answer"], "sources": result["sources"]}


def self_reflect(state: dict) -> dict:
    """Node: self-check answer quality against source documents."""
    query = state["query"]
    answer = state.get("answer", "")
    docs = state.get("reranked_docs", [])
    passed, feedback = _answer_generator.reflect(query, answer, docs)
    return {
        "reflection_passed": passed,
        "reflection_feedback": feedback,
    }
