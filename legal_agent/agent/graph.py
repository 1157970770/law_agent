"""LangGraph StateGraph for Agentic RAG with conversation memory.

Flow:
  optimize_query → hybrid_retrieve → rerank → generate_answer → finalize

Uses MemorySaver for persistent conversation state across turns.
"""

import logging
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

logger = logging.getLogger(__name__)


def build_agent_graph():
    """Build the Agentic RAG LangGraph with conversation memory.

    Returns (graph, memory): compiled graph and MemorySaver instance.
    The caller must pass a thread_id in config for conversation continuity.
    """
    from legal_agent.agent.tools import (
        optimize_query,
        hybrid_retrieve,
        rerank,
        generate_answer,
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
    """Build a retrieval-only graph (no answer generation).

    Used by streaming UI to get reranked docs, then stream LLM output
    directly without going through the graph's generate_answer node.

    Returns graph: compiled StateGraph (no checkpointer).
    """
    from legal_agent.agent.tools import (
        optimize_query,
        hybrid_retrieve,
        rerank,
    )

    workflow = StateGraph(dict)

    workflow.add_node("optimize_query", optimize_query)
    workflow.add_node("hybrid_retrieve", hybrid_retrieve)
    workflow.add_node("rerank", rerank)

    workflow.set_entry_point("optimize_query")
    workflow.add_edge("optimize_query", "hybrid_retrieve")
    workflow.add_edge("hybrid_retrieve", "rerank")
    workflow.add_edge("rerank", END)

    # No checkpointer needed — retrieval is stateless, chat_history managed in app
    graph = workflow.compile()
    return graph
