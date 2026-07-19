# 检索开关：基线（纯向量+阈值）/ 混合（RRF）/ rerank 精排与异常降级
import numpy as np
import pytest

import LinxiAgent.rag.store as store


@pytest.fixture
def rag_env(monkeypatch):
    chunks = [
        {"text": "Redis 持久化 RDB 快照", "source": "redis.pdf", "chunk_id": 0},
        {"text": "AOF 追加日志", "source": "redis.pdf", "chunk_id": 1},
        {"text": "MySQL InnoDB 引擎", "source": "mysql.pdf", "chunk_id": 2},
    ]
    monkeypatch.setattr(store, "_chunks", chunks)
    monkeypatch.setattr(store, "_rag_settings", lambda: {
        "top_k": 2, "score_min": 0.5, "use_bm25": True, "use_rerank": True,
        "rerank_candidates": 3,
    })

    import faiss
    index = faiss.IndexFlatIP(2)
    index.add(np.array([[1, 0], [0, 1], [-1, 0]], dtype="float32"))
    monkeypatch.setattr(store, "_doc_index", index)
    # query 向量与 chunk0 完全同向：余弦分 1.0 / 0.0 / -1.0
    monkeypatch.setattr(store, "embed", lambda q: np.array([1, 0], dtype="float32"))
    return chunks


def test_baseline_filters_by_score(rag_env):
    hits = store.retrieve("q", use_bm25=False, use_rerank=False)
    assert [h["chunk_id"] for h in hits] == [0]
    assert hits[0]["score"] > 0.9


def test_hybrid_uses_rrf_order(rag_env, monkeypatch):
    class FakeBM25:
        def get_scores(self, tokens):
            return np.array([0.0, 9.0, 5.0])  # BM25 认为 chunk1 最好

    monkeypatch.setattr(store, "_bm25", FakeBM25())
    hits = store.retrieve("q", use_bm25=True, use_rerank=False)
    # RRF 融合后 chunk1（向量第 2 + BM25 第 1）应排最前
    assert hits[0]["chunk_id"] == 1


def test_rerank_decides_final_order(rag_env, monkeypatch):
    monkeypatch.setattr(store, "_bm25", None)
    monkeypatch.setattr(store, "rerank", lambda q, docs, top_n: [(1, 0.9), (0, 0.8)])
    hits = store.retrieve("q")
    assert [h["chunk_id"] for h in hits] == [1, 0]
    assert hits[0]["score"] == pytest.approx(0.9)


def test_rerank_failure_falls_back_to_rrf(rag_env, monkeypatch):
    monkeypatch.setattr(store, "_bm25", None)

    def boom(q, docs, top_n):
        raise RuntimeError("服务挂了")

    monkeypatch.setattr(store, "rerank", boom)
    hits = store.retrieve("q")
    assert [h["chunk_id"] for h in hits] == [0, 1]  # 保持 RRF 顺序，不崩
