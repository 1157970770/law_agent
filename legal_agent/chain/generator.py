"""Answer generation and self-reflection for legal Q&A."""

import logging
from langchain_core.language_models import BaseChatModel
from langchain_core.documents import Document

from legal_agent.chain.prompts import (
    ANSWER_PROMPT,
    SHORT_ANSWER_PROMPT,
    REFLECT_PROMPT,
    ASSESS_SYSTEM,
    SUGGESTIONS_DELIMITER,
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
        chat_history: list[dict] | None = None,
        case_context: str = "",
        is_simple: bool = False,
    ) -> dict:
        """Generate a legal answer based on retrieved documents.

        Args:
            question: User's question.
            documents: Re-ranked relevant documents.
            chat_history: Previous conversation turns (list of {role, content}).
            case_context: Optional pre-formatted real case judgment references.

        Returns:
            dict with keys: answer, sources
        """
        # Build context with structured legal metadata
        context_parts = []
        for i, doc in enumerate(documents, start=1):
            page = doc.metadata.get("page", "?")
            law_name = doc.metadata.get("law_name") or doc.metadata.get("source", "法律")
            art = doc.metadata.get("article_no", "")
            crime = doc.metadata.get("crime_name", "")
            header = f"[参考{i}] 《{law_name}》"
            if art:
                header += f" {art}"
            if crime:
                header += f" 【{crime}】"
            context_parts.append(f"{header} 第{page}页\n{doc.page_content}")
        context = "\n\n---\n\n".join(context_parts)

        # Append real case judgments if available
        if case_context:
            context += "\n\n# 相关真实判例\n" + case_context

        # Build conversation history for context
        history_text = ""
        if chat_history:
            lines = []
            for turn in chat_history[-6:]:
                role = "User" if turn["role"] == "user" else "Assistant"
                lines.append(f"{role}: {turn['content'][:300]}")
            if lines:
                history_text = "## Conversation history\n" + "\n".join(lines) + "\n\n"

        question_with_context = history_text + question if history_text else question

        prompt_template = SHORT_ANSWER_PROMPT if is_simple else ANSWER_PROMPT
        prompt_text = prompt_template.format(
            context=context,
            question=question_with_context,
        )

        response = self._llm.invoke(prompt_text)

        # Extract sources from metadata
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
                    "snippet": doc.page_content[:200],
                    "rerank_score": doc.metadata.get("rerank_score"),
                })

        return {
            "answer": response.content.strip(),
            "sources": sources,
        }

    def generate_stream(
        self,
        question: str,
        documents: list[Document],
        chat_history: list[dict] | None = None,
        case_context: str = "",
        is_simple: bool = False,
    ):
        """Stream answer tokens, capture suggestions inline.

        The LLM is prompted to output answer text followed by
        ``---SUGGESTIONS---`` and 3 follow-up questions.
        This method streams answer tokens, detects the delimiter,
        and stores parsed suggestions in ``self.suggestions``.

        Yields:
            str tokens for the answer portion only.
        """
        self.suggestions: list[str] = []

        # Build context
        context_parts = []
        for i, doc in enumerate(documents, start=1):
            page = doc.metadata.get("page", "?")
            law_name = doc.metadata.get("law_name") or doc.metadata.get("source", "法律")
            art = doc.metadata.get("article_no", "")
            crime = doc.metadata.get("crime_name", "")
            header = f"[参考{i}] 《{law_name}》"
            if art:
                header += f" {art}"
            if crime:
                header += f" 【{crime}】"
            context_parts.append(f"{header} 第{page}页\n{doc.page_content}")
        context = "\n\n---\n\n".join(context_parts)

        # Append real case judgments if available
        if case_context:
            context += "\n\n# 相关真实判例\n" + case_context

        # Build conversation history
        history_text = ""
        if chat_history:
            lines = []
            for turn in chat_history[-6:]:
                role = "User" if turn["role"] == "user" else "Assistant"
                lines.append(f"{role}: {turn['content'][:300]}")
            if lines:
                history_text = "## Conversation history\n" + "\n".join(lines) + "\n\n"

        question_with_context = history_text + question if history_text else question

        prompt_template = SHORT_ANSWER_PROMPT if is_simple else ANSWER_PROMPT
        prompt_text = prompt_template.format(
            context=context,
            question=question_with_context,
        )

        # Stream tokens, detecting the suggestions delimiter in-flight
        delimiter = SUGGESTIONS_DELIMITER
        delimiter_found = False
        buffer = ""          # sliding window for delimiter detection
        post_delimiter = ""  # content after delimiter → suggestions

        for chunk in self._llm.stream(prompt_text):
            if not chunk.content:
                continue

            if delimiter_found:
                post_delimiter += chunk.content
                continue

            buffer += chunk.content
            didx = buffer.find(delimiter)
            if didx >= 0:
                delimiter_found = True
                before = buffer[:didx]
                if before:
                    yield before
                post_delimiter = buffer[didx + len(delimiter):]
                buffer = ""
            else:
                # Yield the safe prefix — keep trailing chars that could
                # be the start of a partial delimiter match.
                safe_cut = max(0, len(buffer) - len(delimiter) + 1)
                if safe_cut > 0:
                    yield buffer[:safe_cut]
                    buffer = buffer[safe_cut:]

        # Flush remaining buffer if delimiter was never emitted
        if not delimiter_found and buffer:
            yield buffer

        self.suggestions = self._parse_suggestions(post_delimiter)

    @staticmethod
    def _parse_suggestions(text: str) -> list[str]:
        """Parse suggestion lines from post-delimiter text."""
        lines = []
        for line in text.strip().split("\n"):
            line = line.strip()
            # Strip common numbering patterns
            import re
            line = re.sub(r'^[\d\.\s、\-\*]+', '', line).strip()
            if line and len(line) <= 30:
                lines.append(line)
        return lines[:3]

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
