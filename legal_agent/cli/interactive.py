"""Command-line interactive Q&A interface for the legal agent.

Usage:
    python -m legal_agent.cli.interactive
"""

import sys
import logging
from pathlib import Path

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(levelname)s [%(name)s] %(message)s",
    )
    # Suppress noisy libs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)


def create_llm():
    """Create LLM instance based on config."""
    from legal_agent.config import settings

    if settings.llm_mode == "deepseek":
        from langchain_deepseek import ChatDeepSeek
        return ChatDeepSeek(
            model=settings.llm_model_name,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            api_key=settings.deepseek_api_key or None,
        )
    elif settings.llm_mode == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.llm_model_name,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            api_key=settings.openai_api_key or None,
        )
    else:
        raise ValueError(f"Unknown LLM mode: {settings.llm_mode}")


def load_components():
    """Load all RAG components: embeddings, stores, tools, and agent graph."""
    from legal_agent.config import settings, resolve_path
    from legal_agent.embeddings.embedding_factory import create_embeddings
    from legal_agent.vectorstore.store_manager import VectorStoreManager
    from legal_agent.vectorstore.bm25_index import BM25Index
    from legal_agent.agent.tools import init_tools
    from legal_agent.agent.graph import build_agent_graph

    print("正在初始化法律知识库...")

    # Embeddings
    print(f"  [1/5] 加载嵌入模型: {settings.embedding_model_name}")
    embeddings = create_embeddings(
        mode=settings.embedding_mode,
        model_name=settings.embedding_model_name,
    )

    # Chroma — try unified collection first, fall back to legacy
    chroma_dir = str(resolve_path(settings.chroma_persist_dir))
    print(f"  [2/5] 加载向量库: {chroma_dir}")
    manager = VectorStoreManager(embeddings, chroma_dir)

    # Collection name: prefer law_all (new), fall back to criminal_law (legacy)
    collection_all = getattr(settings, "kb_collection_all", "law_all")
    if manager.exists(collection_all):
        collection_name = collection_all
    elif manager.exists("criminal_law"):
        collection_name = "criminal_law"
        print(f"  (使用旧版 collection: criminal_law)")
    else:
        print("\n错误: 向量库不存在。请先运行 ingest 脚本：")
        print("  python scripts/ingest.py")
        sys.exit(1)

    chroma_store = manager.load(collection_name)

    # BM25 — load from file if available, otherwise rebuild from Chroma
    print("  [3/5] 加载 BM25 索引...")
    bm25_path = str(resolve_path("data/bm25_index.pkl"))
    bm25 = BM25Index()
    if Path(bm25_path).exists():
        bm25 = BM25Index.load(bm25_path)
        print(f"    已加载: {bm25_path}")
    else:
        # Rebuild from Chroma docs (legacy fallback)
        all_docs_data = chroma_store.get()
        from langchain_core.documents import Document
        bm25_docs = []
        for i, text in enumerate(all_docs_data.get("documents", [])):
            meta = all_docs_data.get("metadatas", [])[i] if all_docs_data.get("metadatas") else {}
            bm25_docs.append(Document(page_content=text, metadata=meta or {}))
        if bm25_docs:
            bm25.build(bm25_docs)
        else:
            print("\n错误: 向量库为空。请重新运行 ingest 脚本。")
            sys.exit(1)

    # LLM
    print(f"  [4/5] 初始化 LLM: {settings.llm_mode}/{settings.llm_model_name}")
    llm = create_llm()

    # Agent tools + graph
    print("  [5/5] 构建 Agent 工作流...")
    init_tools(llm, chroma_store, bm25)
    graph = build_agent_graph()

    return graph


def print_result(result: dict, verbose: bool = False) -> None:
    """Print agent result with optional source details."""
    answer = result.get("answer", "")
    sources = result.get("sources", [])

    print(f"\n回答：\n{answer}")

    if sources and verbose:
        print("\n" + "─" * 50)
        print("参考来源：")
        for s in sources:
            page = s.get("page", "?")
            snippet = s.get("snippet", "")[:150]
            score = s.get("rerank_score")
            score_str = f" (得分: {score:.2f})" if score else ""
            print(f"  [第{page}页{score_str}] {snippet}...")

    # Debug info
    if verbose:
        assess = result.get("assess_reason", "")
        if assess:
            print(f"\n检索评估: {assess}")
        feedback = result.get("reflection_feedback", "")
        if feedback:
            print(f"\n自检反馈: {feedback}")
        attempt = result.get("attempt", 0)
        if attempt > 1:
            print(f"\n检索尝试次数: {attempt}")


def main():
    """Main interactive loop."""
    import argparse
    parser = argparse.ArgumentParser(description="中国刑法问答助手")
    parser.add_argument("-v", "--verbose", action="store_true", help="显示详细检索信息")
    args = parser.parse_args()

    _setup_logging(verbose=args.verbose)

    print("=" * 50)
    print("  中国刑法 Agentic RAG 问答系统")
    print("=" * 50)

    try:
        graph = load_components()
    except Exception as e:
        print(f"\n初始化失败: {e}")
        if not args.verbose:
            print("  (使用 -v 查看详细错误信息)")
        sys.exit(1)

    print("\n就绪！输入问题开始查询（输入 'exit' 退出，'verbose' 切换详情）\n")

    verbose = args.verbose

    while True:
        try:
            query = input(">> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not query:
            continue

        if query.lower() in ("exit", "quit", "退出", "q"):
            print("再见！")
            break

        if query.lower() in ("verbose", "v"):
            verbose = not verbose
            print(f"详细模式: {'开' if verbose else '关'}")
            continue

        # ── Run agent ──
        initial_state = {
            "query": query,
            "max_retries": 3,
            "attempt": 0,
        }

        try:
            result = graph.invoke(initial_state)
            print_result(result, verbose=verbose)
        except Exception as e:
            print(f"\n查询出错: {e}")
            if verbose:
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    main()
