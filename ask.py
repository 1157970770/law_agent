"""终端问答 - 用法: python ask.py "你的问题"

Usage:
    python ask.py "盗窃罪的量刑标准是什么"
    python ask.py                     # 交互模式
"""
import sys, warnings, os
warnings.filterwarnings("ignore")
os.environ["PYTHONIOENCODING"] = "utf-8"

sys.path.insert(0, "h:/law_agent")
from legal_agent.config import settings, resolve_path
from legal_agent.embeddings.embedding_factory import create_embeddings
from legal_agent.vectorstore.store_manager import VectorStoreManager
from legal_agent.vectorstore.bm25_index import BM25Index
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek
from legal_agent.agent.tools import init_tools
from legal_agent.agent.graph import build_agent_graph

# --- Init ---
print("Loading...", end=" ", flush=True)
embeddings = create_embeddings(mode="local")
manager = VectorStoreManager(embeddings, str(resolve_path(settings.chroma_persist_dir)))
store = manager.load()
all_docs = store.get()
bm25 = BM25Index()
bm25.build([
    Document(page_content=text, metadata=(all_docs.get("metadatas", [])[i] if all_docs.get("metadatas") else {}) or {})
    for i, text in enumerate(all_docs.get("documents", []))
])
llm = ChatDeepSeek(model="deepseek-chat", temperature=0.1, max_tokens=2048)
init_tools(llm, store, bm25)
graph = build_agent_graph()
print("OK\n")

# --- Get question ---
if len(sys.argv) > 1:
    questions = [" ".join(sys.argv[1:])]
else:
    try:
        q = input("Question: ").strip()
        questions = [q] if q else []
    except (EOFError, KeyboardInterrupt):
        questions = []

# --- Run ---
for q in questions:
    print(f"Q: {q}")
    print("-" * 50)
    result = graph.invoke({"query": q, "max_retries": 2, "attempt": 0})
    print(result.get("answer", "ERROR"))
    print()
    for s in result.get("sources", []):
        print(f"  src: pg{s.get('page','?')} score={s.get('rerank_score',0):.2f}")
    print()
