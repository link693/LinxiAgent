# 强制重建知识库索引
#   python -m LinxiAgent.rag.rebuild
from __future__ import annotations

from LinxiAgent.rag.store import build_index, rag_stats


def main() -> None:
    print("[RAG] 开始强制重建索引...")
    build_index(force_rebuild=True)
    print(f"[RAG] 完成：{rag_stats()}")


if __name__ == "__main__":
    main()
