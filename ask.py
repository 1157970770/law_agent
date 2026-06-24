"""快速测试脚本：直接在终端输入问题，获取回答。
用法：
    python ask.py "盗窃罪的量刑标准是什么"
    python ask.py
"""

import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "h:/law_agent")

from legal_agent.config import settings, resolve_path
from legal_agent.embeddings.embedding_factory import create_embeddings
from legal_agent.vectorstore.store_manager import VectorStoreManager
from legal_agent.vectorstore.bm25_index import BM25Index
from langchain_core.documents import Document
from langchain_deepseek import ChatDeepSeek
from legal_agent.agent.tools import init_tools
from legal_agent.agent.graph import build_agent_graph

print("初始化...", end=" ", flush=True)

embeddings = create_embeddings(mode="local")
manager = VectorStoreManager(embeddings, str(resolve_path(settings.chroma_persist_dir)))
store = manager.load()
bm25 = BM25Index.load(str(resolve_path("data/bm25_index.pkl")))
llm = ChatDeepSeek(model="deepseek-chat", temperature=0.1, max_tokens=2048)
init_tools(llm, store, bm25)
graph = build_agent_graph()

print("就绪\n")

# 获取问题
if len(sys.argv) > 1:
    questions = [" ".join(sys.argv[1:])]
else:
    questions = [input("⚖️  请输入问题: ").strip()]

for q in questions:
    if not q:
        continue
    print(f"问题: {q}")
    print("-" * 50)

    result = graph.invoke({"query": q, "max_retries": 2, "attempt": 0})

    print(result["answer"])
    print()

    # 来源
    for s in result.get("sources", []):
        pg = s.get("page", "?")
        sc = s.get("rerank_score", 0)
        print(f"  [第{pg}页 得分{sc:.2f}]")
    print()
