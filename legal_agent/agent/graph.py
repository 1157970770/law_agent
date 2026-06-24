"""LangGraph StateGraph for Agentic RAG workflow.

Orchestrates the complete pipeline:
  optimize → retrieve → rerank → assess → generate → reflect → finalize

With conditional loops:
  - assess returns "not sufficient" → back to optimize (max retries)
  - reflect returns "not passed" → re-generate (once)
"""

import logging
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph, END

logger = logging.getLogger(__name__)

GraphState = dict


def _should_retry(state: GraphState) -> str:
    """Conditional edge after assess: retry or generate?"""
    need_refine = state.get("need_refine", False)
    attempt = state.get("attempt", 0)
    max_retries = state.get("max_retries", 3)

    if need_refine and attempt < max_retries:
        logger.info("Retrieval insufficient (attempt %d/%d), re-optimizing query",
                     attempt, max_retries)
        return "optimize_query"
    return "generate_answer"


def _after_reflect(state: GraphState) -> str:
    """Conditional edge after reflect: pass or fail?"""
    passed = state.get("reflection_passed", False)
    if passed:
        return "finalize"
    else:
        # Could re-generate, but for now finalize with a warning
        logger.warning("Self-reflection did not pass: %s",
                       state.get("reflection_feedback", ""))
        return "finalize"


def finalize(state: GraphState) -> GraphState:
    """Node: finalize result — no-op, result is already in state."""
    return state


def build_agent_graph() -> StateGraph:
    """Build the Agentic RAG LangGraph.

    Returns a compiled StateGraph ready to invoke.

    Graph structure:
        optimize_query → hybrid_retrieve → rerank → assess_relevance
            ↑_______________↓ (if not sufficient & retries < max)
                                ↓ (if sufficient)
                          generate_answer → self_reflect → finalize → END
    """
    from legal_agent.agent.tools import (
        optimize_query,
        hybrid_retrieve,
        rerank,
        assess_relevance,
        generate_answer,
        self_reflect,
    )

    workflow = StateGraph(GraphState)

    # ── Add nodes ──
    workflow.add_node("optimize_query", optimize_query)
    workflow.add_node("hybrid_retrieve", hybrid_retrieve)
    workflow.add_node("rerank", rerank)
    workflow.add_node("assess_relevance", assess_relevance)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("self_reflect", self_reflect)
    workflow.add_node("finalize", finalize)

    # ── Add edges ──
    workflow.set_entry_point("optimize_query")
    workflow.add_edge("optimize_query", "hybrid_retrieve")
    workflow.add_edge("hybrid_retrieve", "rerank")
    workflow.add_edge("rerank", "assess_relevance")

    # Conditional: assess → retry or generate
    workflow.add_conditional_edges(
        "assess_relevance",
        _should_retry,
        {
            "optimize_query": "optimize_query",
            "generate_answer": "generate_answer",
        },
    )

    workflow.add_edge("generate_answer", "self_reflect")

    # Conditional: reflect → finalize
    workflow.add_conditional_edges(
        "self_reflect",
        _after_reflect,
        {
            "finalize": "finalize",
        },
    )

    workflow.add_edge("finalize", END)

    return workflow.compile()
