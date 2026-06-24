"""CLI chat test for the law agent.

Usage:
    python ask.py "正当防卫是什么"
    python ask.py              # interactive
"""

import sys, warnings, pickle, uuid
warnings.filterwarnings("ignore")
sys.path.insert(0, "h:/law_agent")

from legal_agent.config import settings, resolve_path
from legal_agent.embeddings.embedding_factory import create_embeddings
from legal_agent.vectorstore.store_manager import VectorStoreManager
from legal_agent.vectorstore.bm25_index import BM25Index
from langchain_deepseek import ChatDeepSeek
from rank_bm25 import BM25Okapi
from legal_agent.agent.tools import init_tools
from legal_agent.agent.graph import build_agent_graph

print("Init...", end=" ", flush=True)

embeddings = create_embeddings(mode="local")
manager = VectorStoreManager(embeddings, str(resolve_path(settings.chroma_persist_dir)))
store = manager.load()

pkl_file = str(resolve_path("data/bm25_index.pkl"))
with open(pkl_file, "rb") as f:
    data = pickle.load(f)
bm25 = BM25Index()
bm25._documents = data["documents"]
bm25._corpus = data["corpus"]
bm25._bm25 = BM25Okapi(bm25._corpus)

llm = ChatDeepSeek(model="deepseek-chat", temperature=0.1, max_tokens=2048)
init_tools(llm, store, bm25)
graph, memory = build_agent_graph()

print("OK\n")

# ── Questions ──
if len(sys.argv) > 1:
    questions = [" ".join(sys.argv[1:])]
else:
    print("Enter questions (Ctrl+C to quit):")
    questions = []
    while True:
        try:
            q = input(">> ").strip()
            if q:
                questions.append(q)
                break
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)

# ── Conversation loop ──
thread_id = uuid.uuid4().hex
chat_history = []

for q in questions:
    print(f"\nQ: {q}")
    print("-" * 50)

    result = graph.invoke(
        {"query": q, "chat_history": chat_history},
        config={"configurable": {"thread_id": thread_id}},
    )

    print(result["answer"])
    print()

    for s in result.get("sources", []):
        pg = s.get("page", "?")
        sc = s.get("rerank_score", 0)
        print(f"  [p.{pg} score={sc:.2f}]")

    chat_history = result.get("chat_history", [])

    # Interactive multi-turn
    if len(sys.argv) <= 1:
        while True:
            try:
                follow = input("\n>> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                sys.exit(0)
            if not follow:
                continue
            if follow in (":q", ":quit", "exit"):
                sys.exit(0)

            print(f"\nQ: {follow}")
            print("-" * 50)
            result = graph.invoke(
                {"query": follow, "chat_history": chat_history},
                config={"configurable": {"thread_id": thread_id}},
            )
            print(result["answer"])
            print()
            for s in result.get("sources", []):
                print(f"  [p.{s.get('page','?')} score={s.get('rerank_score',0):.2f}]")
            chat_history = result.get("chat_history", [])
