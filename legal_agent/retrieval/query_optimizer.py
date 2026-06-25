"""Query optimization: rewrite, expand, and decompose legal queries.

Transforms user questions from colloquial Chinese into precise
legal search queries for better retrieval.
"""

from dataclasses import dataclass, field
from langchain_core.language_models import BaseChatModel


@dataclass
class QueryPlan:
    """Result of query optimization."""
    original: str
    rewritten: str = ""
    expansions: list[str] = field(default_factory=list)
    sub_queries: list[str] = field(default_factory=list)

    @property
    def all_queries(self) -> list[str]:
        """Return all optimized queries (rewritten first, then expansions)."""
        queries = []
        if self.rewritten:
            queries.append(self.rewritten)
        queries.extend(self.expansions)
        queries.extend(self.sub_queries)
        return queries if queries else [self.original]


REWRITE_SYSTEM = """你是一位精通中国法律的助手。你的任务是将用户的口语化法律问题改写为精确的法律检索查询。

要求：
1. 使用专业法律术语替代口语词汇（如"偷东西"→"盗窃"，"打人"→"故意伤害"，"欠钱不还"→"债务违约"）
2. 明确法律概念名称
3. 如果用户问题已经足够精确，直接返回原问题
4. 只输出改写后的查询，不要加任何解释"""

EXPAND_SYSTEM = """你是一位精通中国法律的助手。基于用户的问题，生成3个相关的法律检索查询变体，以覆盖不同角度。

要求：
1. 每个变体从不同法律维度切入（如法条规定、构成要件/认定标准、法律责任/处理方式等）
2. 使用精确的法律术语
3. 每行一个查询，最多3行
4. 只输出查询，不要编号或解释"""

DECOMPOSE_SYSTEM = """你是一位精通中国法律的助手。判断以下问题是否需要拆分为子问题。如果需要，将复杂问题拆分为2-3个子问题。

要求：
1. 仅当问题涉及多个独立的法律概念或需要对比分析时才拆分
2. 简单问题直接回答"无需拆分"
3. 每个子问题一行
4. 只输出子问题或"无需拆分"，不要编号或解释"""


class QueryOptimizer:
    """Optimizes user queries for Chinese legal retrieval.

    Uses LLM to rewrite colloquial questions into legal terminology,
    generate query variants, and decompose complex questions.
    """

    def __init__(self, llm: BaseChatModel):
        self._llm = llm

    def rewrite(self, query: str) -> str:
        """Rewrite colloquial query into legal search terms.

        Example: "偷东西怎么判" → "盗窃罪的量刑标准"
        """
        from langchain_core.messages import SystemMessage, HumanMessage

        response = self._llm.invoke([
            SystemMessage(content=REWRITE_SYSTEM),
            HumanMessage(content=query),
        ])
        rewritten = response.content.strip()
        return rewritten if rewritten else query

    def expand(self, query: str) -> list[str]:
        """Generate 3 variant queries covering different legal angles.

        Example: "正当防卫" → ["正当防卫构成要件", "防卫过当认定", "特殊防卫权"]
        """
        from langchain_core.messages import SystemMessage, HumanMessage

        response = self._llm.invoke([
            SystemMessage(content=EXPAND_SYSTEM),
            HumanMessage(content=query),
        ])
        expansions = [
            line.strip()
            for line in response.content.strip().split("\n")
            if line.strip()
        ]
        return expansions[:3]

    def decompose(self, query: str) -> list[str]:
        """Decompose a complex question into sub-questions.

        Example: "抢劫和抢夺区别" → ["抢劫罪构成要件与量刑", "抢夺罪构成要件与量刑"]
        """
        from langchain_core.messages import SystemMessage, HumanMessage

        response = self._llm.invoke([
            SystemMessage(content=DECOMPOSE_SYSTEM),
            HumanMessage(content=query),
        ])
        content = response.content.strip()
        if "无需拆分" in content:
            return []
        return [line.strip() for line in content.split("\n") if line.strip()]

    def optimize(self, query: str) -> QueryPlan:
        """Full optimization pipeline: rewrite + expand + decompose.

        expand() and decompose() run in parallel after rewrite()
        since they share no dependency on each other.
        This saves one LLM call's latency (~1-3s).

        Args:
            query: Raw user question.

        Returns:
            QueryPlan with rewritten, expanded, and sub-queries.
        """
        from concurrent.futures import ThreadPoolExecutor

        plan = QueryPlan(original=query)

        # Step 1: Rewrite (must complete before expand/decompose)
        plan.rewritten = self.rewrite(query)
        base = plan.rewritten or query

        # Step 2 + 3: Expand and decompose in parallel
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_expand = pool.submit(self.expand, base)
            fut_decompose = pool.submit(self.decompose, base)
            plan.expansions = fut_expand.result()
            plan.sub_queries = fut_decompose.result()

        return plan
