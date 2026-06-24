"""Answer generation and self-reflection for legal Q&A."""

import logging
from langchain_core.language_models import BaseChatModel
from langchain_core.documents import Document
from langchain.chains.combine_documents import create_stuff_documents_chain

from legal_agent.chain.prompts import (
    ANSWER_PROMPT,
    REFLECT_PROMPT,
    ASSESS_SYSTEM,
)

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """Generates legal answers with source citations and self-checks.

    Uses DeepSeek (or configurable LLM) to produce answers based on
    retrieved legal documents, then reflects on quality.
    """

    def __init__(self, llm: BaseChatModel):
        self._llm = llm

    def generate(
        self,
        question: str,
        documents: list[Document],
    ) -> dict:
        """Generate a legal answer based on retrieved documents.

        Args:
            question: User's question.
            documents: Re-ranked relevant documents.

        Returns:
            dict with keys: answer, sources
        """
        # Build context from documents
        context_parts = []
        for i, doc in enumerate(documents, start=1):
            page = doc.metadata.get("page", "?")
            source = doc.metadata.get("source", "刑法")
            context_parts.append(
                f"[参考{i}] 《{source}》第{page}页\n{doc.page_content}"
            )
        context = "\n\n---\n\n".join(context_parts)

        # Format prompt
        prompt_text = ANSWER_PROMPT.format(
            context=context,
            question=question,
        )

        response = self._llm.invoke(prompt_text)

        # Extract sources from metadata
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

        return {
            "answer": response.content.strip(),
            "sources": sources,
        }

    def assess_relevance(
        self,
        question: str,
        documents: list[Document],
    ) -> tuple[bool, str]:
        """Assess whether retrieved documents are sufficient to answer.

        Args:
            question: User's question.
            documents: Retrieved candidate documents.

        Returns:
            (is_sufficient, reason) tuple.
        """
        if not documents:
            return False, "未检索到任何相关法律条文"

        context = "\n\n".join(
            d.page_content[:300] for d in documents[:10]
        )

        prompt = ASSESS_SYSTEM.format(question=question, context=context)
        response = self._llm.invoke(prompt)
        content = response.content.strip()

        is_sufficient = "充分" in content and "不充分" not in content
        return is_sufficient, content

    def reflect(
        self,
        question: str,
        answer: str,
        documents: list[Document],
    ) -> tuple[bool, str]:
        """Self-reflect on answer quality.

        Args:
            question: Original user question.
            answer: Generated answer to check.
            documents: Source documents for verification.

        Returns:
            (passed, feedback) tuple.
        """
        context = "\n\n".join(
            d.page_content for d in documents
        )

        prompt = REFLECT_PROMPT.format(
            context=context,
            answer=answer,
            question=question,
        )
        response = self._llm.invoke(prompt)
        content = response.content.strip()

        passed = "通过" in content and "不通过" not in content
        return passed, content
