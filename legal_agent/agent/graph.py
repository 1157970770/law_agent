"""LangGraph StateGraph for Agentic RAG pipeline.

Pipeline:
  input_guard → detect_domains → classify_question
    ├─ "simple" → hybrid → rerank → (ready for streaming)
    └─ "complex" → optimize → hybrid → rerank → accumulate
                  → assess_relevance
                    ├─ sufficient → (ready for streaming)
                    └─ insufficient → refine → (loop back to hybrid)

After the graph completes, app.py handles:
  - generate_answer (streaming)
  - self_reflect (post-generation check)
  - output_guard (disclaimers, citation checks)

This split keeps the graph focused on routing + retrieval while
preserving the streaming answer experience.
"""

import logging
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# Pipeline Graph — Routing + Retrieval + Agent Loop
# ═══════════════════════════════════════════════════════════════

def build_pipeline_graph():
    """Build the routing + retrieval + agent-loop graph.

    Does NOT include generate_answer or self_reflect — those are
    handled by the caller (app.py) for streaming support.

    State keys after completion:
      - blocked: bool, block_reason: str (if input guard blocked)
      - route: "simple" | "complex"
      - reranked_docs: list[Document] (final docs for generation)
      - accumulated_docs: list[Document] (complex path, cross-iteration)
      - attempt: int (number of retrieval iterations used)
      - assess_reason: str (relevance assessment result)
      - guardrail_checks: list[str] (guard results)

    Returns compiled graph (no checkpointer).
    """
    from legal_agent.agent.tools import (
        classify_question,
        optimize_query,
        hybrid_retrieve,
        rerank,
        retrieve_cases,
        accumulate_docs,
        assess_relevance,
        refine_query,
        input_guard,
        detect_domains,
        route_after_assess,
    )

    workflow = StateGraph(dict)

    # ── Nodes ──
    workflow.add_node("input_guard", input_guard)
    workflow.add_node("detect_domains", detect_domains)
    workflow.add_node("classify_question", classify_question)
    workflow.add_node("optimize_query", optimize_query)
    workflow.add_node("hybrid_retrieve", hybrid_retrieve)
    workflow.add_node("rerank", rerank)
    workflow.add_node("retrieve_cases", retrieve_cases)
    workflow.add_node("accumulate_docs", accumulate_docs)
    workflow.add_node("assess_relevance", assess_relevance)
    workflow.add_node("refine_query", refine_query)

    # ── Entry ──
    workflow.set_entry_point("input_guard")

    # Blocked → END, else → detect_domains → classify_question
    workflow.add_conditional_edges(
        "input_guard",
        lambda s: "blocked" if s.get("blocked") else "proceed",
        {"blocked": END, "proceed": "detect_domains"},
    )
    workflow.add_edge("detect_domains", "classify_question")

    # ── Route: simple → skip optimize (no decompose needed) ──
    # Complex → full optimize for sub-queries and expansions
    workflow.add_conditional_edges(
        "classify_question",
        lambda s: s.get("route", "simple"),
        {
            "simple": "hybrid_retrieve",   # skip optimize_query
            "complex": "optimize_query",
        },
    )

    # Complex: optimize → hybrid → rerank
    workflow.add_edge("optimize_query", "hybrid_retrieve")
    # Shared: hybrid → rerank → retrieve_cases
    workflow.add_edge("hybrid_retrieve", "rerank")
    workflow.add_edge("rerank", "retrieve_cases")

    # ── Branch after retrieve_cases ──
    # Simple: → END (caller streams from reranked_docs + related_cases)
    # Complex: → accumulate → assess → (loop or END)
    workflow.add_conditional_edges(
        "retrieve_cases",
        lambda s: "accumulate" if s.get("route") == "complex" else "done",
        {"accumulate": "accumulate_docs", "done": END},
    )

    # ── Complex: accumulate → assess → (refine loop | END) ──
    workflow.add_edge("accumulate_docs", "assess_relevance")
    workflow.add_conditional_edges(
        "assess_relevance",
        route_after_assess,
        {
            "refine_query": "refine_query",
            "generate_answer": END,     # sufficient → caller generates
            "force_generate": END,       # max iterations → caller generates
        },
    )
    workflow.add_edge("refine_query", "hybrid_retrieve")  # loop back

    graph = workflow.compile()
    logger.info("Pipeline graph compiled: router + retrieval + agent loop")
    return graph


# ═══════════════════════════════════════════════════════════════
# Legacy Graphs — kept for CLI compatibility
# ═══════════════════════════════════════════════════════════════

def build_agent_graph():
    """Original Agentic RAG graph with answer generation (for CLI tools).

    Returns (graph, memory).
    """
    from legal_agent.agent.tools import (
        optimize_query, hybrid_retrieve, rerank, generate_answer,
    )

    workflow = StateGraph(dict)
    workflow.add_node("optimize_query", optimize_query)
    workflow.add_node("hybrid_retrieve", hybrid_retrieve)
    workflow.add_node("rerank", rerank)
    workflow.add_node("generate_answer", generate_answer)

    workflow.set_entry_point("optimize_query")
    workflow.add_edge("optimize_query", "hybrid_retrieve")
    workflow.add_edge("hybrid_retrieve", "rerank")
    workflow.add_edge("rerank", "generate_answer")
    workflow.add_edge("generate_answer", END)

    memory = MemorySaver()
    graph = workflow.compile(checkpointer=memory)
    return graph, memory


def build_retrieval_graph():
    """Retrieval-only graph (for backward compatibility).

    Returns compiled graph (no checkpointer).
    """
    from legal_agent.agent.tools import (
        optimize_query, hybrid_retrieve, rerank,
    )

    workflow = StateGraph(dict)
    workflow.add_node("optimize_query", optimize_query)
    workflow.add_node("hybrid_retrieve", hybrid_retrieve)
    workflow.add_node("rerank", rerank)

    workflow.set_entry_point("optimize_query")
    workflow.add_edge("optimize_query", "hybrid_retrieve")
    workflow.add_edge("hybrid_retrieve", "rerank")
    workflow.add_edge("rerank", END)

    graph = workflow.compile()
    return graph
