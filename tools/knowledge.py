# 工具：本地知识库检索
from __future__ import annotations

from LinxiAgent.rag import retrieve


def search_knowledge(query: str) -> str:
    hits = retrieve(query)
    if not hits:
        return "知识库未找到相关内容（可尝试换个问法，或检查 data/ 是否已重建索引）"
    return "\n\n---\n\n".join(
        f"[来源: {h['source']}#chunk{h['chunk_id']} | 相似度: {h['score']:.3f}]\n{h['text']}"
        for h in hits
    )
