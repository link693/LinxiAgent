# DashScope gte-rerank 重排（对召回候选做精排）
from __future__ import annotations

import dashscope

from LinxiAgent.core.config import load_config

_cfg = load_config()
dashscope.api_key = _cfg["DASHSCOPE_API_KEY"]

RERANK_MODEL = _cfg.get("RERANK_MODEL", "gte-rerank-v2")


def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    """对候选文档按与 query 的相关度精排。

    返回 (原文档下标, 相关分) 列表，按相关度降序，最多 top_n 条。
    """
    if not documents:
        return []
    resp = dashscope.TextReRank.call(
        model=RERANK_MODEL,
        query=query,
        documents=documents,
        top_n=min(top_n, len(documents)),
        return_documents=False,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"rerank 调用失败：{resp.code} {resp.message}")
    return [
        (int(r["index"]), float(r["relevance_score"]))
        for r in resp.output["results"]
    ]
