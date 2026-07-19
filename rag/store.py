# 本地知识库（TinyRAG 思路 + FAISS）
# - data/ 读文件切块（带来源）
# - 批量 Embedding + 持久化到 storage/
# - retrieve() 返回结构化片段（text / source / chunk_id / score）
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import faiss
import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from LinxiAgent.core.config import PKG_DIR, load_config
from LinxiAgent.core.llm import EMBEDDING_MODEL
from LinxiAgent.rag.embeddings import embed, embed_batch
from LinxiAgent.rag.loader import Chunk, ReadFiles
from LinxiAgent.rag.rerank import rerank

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = PKG_DIR / "data"
DEFAULT_STORAGE_DIR = PKG_DIR / "storage"

# 运行时状态
_chunks: list[Chunk] = []
_doc_index = None
_bm25: BM25Okapi | None = None
_meta: dict[str, Any] = {}


def _resolve_dir(value: str | Path | None, default: Path) -> Path:
    path = Path(value or default)
    if not path.is_absolute():
        path = PKG_DIR / path
    return path


def _rag_settings() -> dict[str, Any]:
    cfg = load_config()
    return {
        "data_dir": _resolve_dir(cfg.get("DATA_DIR"), DEFAULT_DATA_DIR),
        "storage_dir": _resolve_dir(cfg.get("STORAGE_DIR"), DEFAULT_STORAGE_DIR),
        "top_k": int(cfg.get("RAG_TOP_K", 3)),
        "score_min": float(cfg.get("RAG_SCORE_MIN", 0.25)),
        "chunk_size": int(cfg.get("RAG_CHUNK_SIZE", 600)),
        "chunk_overlap": int(cfg.get("RAG_CHUNK_OVERLAP", 150)),
        "batch_size": int(cfg.get("RAG_BATCH_SIZE", 10)),
        # 增强检索开关（均为 "true"/"false" 字符串配置，默认开）
        "use_bm25": str(cfg.get("RAG_USE_BM25", "true")).lower() == "true",
        "use_rerank": str(cfg.get("RAG_USE_RERANK", "true")).lower() == "true",
        "rerank_candidates": int(cfg.get("RAG_RERANK_CANDIDATES", 10)),
    }


# BM25 关键词检索索引（内存结构，随 chunks 加载/重建而构建）
def _build_bm25() -> None:
    global _bm25
    if not _chunks:
        _bm25 = None
        return
    corpus = [list(jieba.lcut(c.get("text", ""))) for c in _chunks]
    _bm25 = BM25Okapi(corpus)


# 用 chunk 列表构建 FAISS 索引
def _build_faiss(chunks: list[Chunk], batch_size: int = 10):
    if not chunks:
        raise ValueError("没有可索引的文档，请在 LinxiAgent/data/ 放入 md/txt/pdf。")

    texts = [c["text"] for c in chunks]
    vectors = embed_batch(texts, batch_size=batch_size)
    faiss.normalize_L2(vectors)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index, vectors


# 持久化
def persist(
    storage_dir: Path,
    chunks: list[Chunk],
    vectors: np.ndarray,
    index,
) -> None:
    storage_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "embedding_model": EMBEDDING_MODEL,
        "chunk_count": len(chunks),
        "dim": int(vectors.shape[1]),
        "sources": sorted({c["source"] for c in chunks}),
    }

    (storage_dir / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # 兼容旧版：纯文本列表
    (storage_dir / "document.json").write_text(
        json.dumps([c["text"] for c in chunks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (storage_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    faiss.write_index(index, str(storage_dir / "index.faiss"))
    np.save(storage_dir / "vectors.npy", vectors)
    logger.info(f"[RAG] 索引已保存到 {storage_dir}（{len(chunks)} 块，模型 {EMBEDDING_MODEL}）")


# 从本地加载
def load_vector(storage_dir: Path) -> bool:
    global _chunks, _doc_index, _meta

    index_path = storage_dir / "index.faiss"
    chunks_path = storage_dir / "chunks.json"
    legacy_doc_path = storage_dir / "document.json"
    meta_path = storage_dir / "meta.json"

    if not index_path.exists():
        return False

    # 优先新格式 chunks.json
    if chunks_path.exists():
        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        _chunks = raw
    elif legacy_doc_path.exists():
        docs = json.loads(legacy_doc_path.read_text(encoding="utf-8"))
        _chunks = [
            {"text": t, "source": "unknown", "chunk_id": i}
            for i, t in enumerate(docs)
        ]
    else:
        return False

    if meta_path.exists():
        _meta = json.loads(meta_path.read_text(encoding="utf-8"))
        saved_model = _meta.get("embedding_model")
        if saved_model and saved_model != EMBEDDING_MODEL:
            logger.warning(
                f"[RAG] 索引模型是 {saved_model}，当前配置是 {EMBEDDING_MODEL}，"
                f"将重建索引以避免向量空间不一致。"
            )
            return False
    else:
        _meta = {}

    _doc_index = faiss.read_index(str(index_path))
    _build_bm25()
    sources = _meta.get("sources") or sorted({c.get("source", "?") for c in _chunks})
    logger.info(
        f"[RAG] 已加载 {len(_chunks)} 个文档块"
        f"（来源文件 {len(sources)} 个）← {storage_dir}"
    )
    return True


# 从 data 重建索引
def build_from_files(
    data_dir: Path | None = None,
    storage_dir: Path | None = None,
    save: bool = True,
):
    global _chunks, _doc_index, _meta

    settings = _rag_settings()
    data_dir = Path(data_dir) if data_dir else settings["data_dir"]
    storage_dir = Path(storage_dir) if storage_dir else settings["storage_dir"]

    reader = ReadFiles(data_dir)
    chunks = reader.get_chunks(
        max_token_len=settings["chunk_size"],
        cover_content=settings["chunk_overlap"],
    )
    if not chunks:
        raise FileNotFoundError(
            f"知识库目录为空或抽不出文字：{data_dir}\n"
            f"请放入可复制文字的 .md / .txt / .pdf。"
        )

    logger.info(
        f"[RAG] 从 {data_dir} 读取 {len(reader.file_list)} 个文件，"
        f"有效切块 {len(chunks)}，开始 Embedding..."
    )

    _chunks = chunks
    _doc_index, vectors = _build_faiss(chunks, batch_size=settings["batch_size"])
    _build_bm25()
    _meta = {
        "embedding_model": EMBEDDING_MODEL,
        "chunk_count": len(chunks),
        "dim": int(vectors.shape[1]),
        "sources": sorted({c["source"] for c in chunks}),
    }
    logger.info(f"[RAG] 已索引 {len(chunks)} 块，维度 {vectors.shape[1]}")

    if save:
        persist(storage_dir, chunks, vectors, _doc_index)

    return _doc_index


# 只删除索引文件，保留 sessions/ 等其他内容
def _clear_index_files(storage_dir: Path) -> None:
    for name in ("index.faiss", "chunks.json", "document.json", "meta.json", "vectors.npy"):
        p = storage_dir / name
        if p.exists():
            p.unlink()


# 启动入口：优先加载；模型不一致或 force 则重建
def build_index(force_rebuild: bool = False):
    global _chunks, _doc_index

    settings = _rag_settings()
    storage_dir = settings["storage_dir"]

    if force_rebuild:
        if storage_dir.exists():
            _clear_index_files(storage_dir)
            logger.info(f"[RAG] 已清空旧索引文件：{storage_dir}（会话在 sessions/，不受影响）")
        return build_from_files(storage_dir=storage_dir, save=True)

    if load_vector(storage_dir):
        return _doc_index

    return build_from_files(storage_dir=storage_dir, save=True)


def _clean_text(text: str) -> str:
    # PDF 抽取的文本可能带孤立代理字符（\ud800-\udfff），
    # 原样发给 API 会在请求体 UTF-8 编码时报错，这里直接丢掉
    return text.encode("utf-8", "ignore").decode("utf-8")


def _make_result(idx: int, score: float = 0.0) -> dict:
    chunk = _chunks[idx]
    return {
        "text": _clean_text(chunk.get("text", "")),
        "source": chunk.get("source", "unknown"),
        "chunk_id": chunk.get("chunk_id", 0),
        "score": score,
    }


def _vector_rank(query: str, k: int) -> list[int]:
    """向量检索，返回按相似度降序的 chunk 下标。"""
    query_vec = embed(query).reshape(1, -1)
    faiss.normalize_L2(query_vec)
    _, indices = _doc_index.search(query_vec, k)
    return [int(i) for i in indices[0] if i >= 0]


def _bm25_rank(query: str, k: int) -> list[int]:
    """BM25 关键词检索，返回按得分降序的 chunk 下标。"""
    if _bm25 is None:
        return []
    scores = _bm25.get_scores(list(jieba.lcut(query)))
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [i for i in order[:k] if scores[i] > 0]


def _rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion：把多个排名列表按名次融合成一个。"""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused, key=lambda i: fused[i], reverse=True)


# 检索：返回结构化片段列表（text / source / chunk_id / score）
# 基线路径（use_bm25=False 且 use_rerank=False）保持纯向量 + 阈值过滤，
# 供评测脚本对比增强前后的命中率。
def retrieve(
    query: str,
    top_k: int | None = None,
    use_bm25: bool | None = None,
    use_rerank: bool | None = None,
) -> list[dict]:
    global _chunks, _doc_index

    if _doc_index is None or not _chunks:
        build_index()

    settings = _rag_settings()
    if top_k is None:
        top_k = settings["top_k"]
    if use_bm25 is None:
        use_bm25 = settings["use_bm25"]
    if use_rerank is None:
        use_rerank = settings["use_rerank"]

    # ---- 基线路径：纯向量 + 分数阈值（原逻辑） ----
    if not use_bm25 and not use_rerank:
        score_min = settings["score_min"]
        query_vec = embed(query).reshape(1, -1)
        faiss.normalize_L2(query_vec)

        # 多取一些再按阈值过滤
        search_k = min(top_k * 3, len(_chunks))
        scores, indices = _doc_index.search(query_vec, search_k)

        results: list[dict] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            s = float(score)
            if s < score_min:
                continue
            results.append(_make_result(int(idx), s))
            if len(results) >= top_k:
                break
        return results

    # ---- 增强路径：向量(+BM25) 候选 → RRF 融合 → gte-rerank 精排 ----
    search_k = min(max(top_k * 3, settings["rerank_candidates"]), len(_chunks))
    rankings = [_vector_rank(query, search_k)]
    if use_bm25:
        rankings.append(_bm25_rank(query, search_k))
    candidates = _rrf(rankings)[: settings["rerank_candidates"]]

    if use_rerank and candidates:
        try:
            docs = [_chunks[i].get("text", "") for i in candidates]
            ranked = rerank(query, docs, top_n=top_k)
            return [_make_result(candidates[i], score) for i, score in ranked]
        except Exception as e:
            # rerank 服务异常时退回 RRF 顺序，保证检索可用
            logger.warning(f"[RAG] rerank 失败，退回 RRF 排序：{e}")

    return [_make_result(i) for i in candidates[:top_k]]


# 简单状态，供 main 打印
def rag_stats() -> str:
    if not _chunks:
        return "知识库未加载"
    sources = _meta.get("sources") or sorted({c.get("source", "?") for c in _chunks})
    model = _meta.get("embedding_model", EMBEDDING_MODEL)
    return f"{len(_chunks)} 块 / {len(sources)} 文件 / 向量模型 {model}"
