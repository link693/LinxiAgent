"""RAG 子包：加载 / 向量化 / 索引 / 检索。"""

from LinxiAgent.rag.store import build_index, rag_stats, retrieve

__all__ = ["build_index", "retrieve", "rag_stats"]
