# RAG：向量化（对应 TinyRAG Embeddings）
from __future__ import annotations

import logging
import time

import numpy as np

from LinxiAgent.core.llm import EMBEDDING_MODEL, client

logger = logging.getLogger(__name__)

_MAX_CHARS = 2000  # 单条过长易触发云端异常 / 超时
_RETRY = 4
_RETRY_BASE_SEC = 1.5


def _clean(text: str) -> str:
    t = text.replace("\n", " ").strip() or " "
    if len(t) > _MAX_CHARS:
        t = t[:_MAX_CHARS]
    return t


def _embed_once(inputs: list[str]):
    return client.embeddings.create(model=EMBEDDING_MODEL, input=inputs)


def _embed_with_retry(inputs: list[str], *, where: str):
    last: Exception | None = None
    for attempt in range(1, _RETRY + 1):
        try:
            return _embed_once(inputs)
        except Exception as e:
            last = e
            wait = _RETRY_BASE_SEC * (2 ** (attempt - 1))
            logger.warning(
                f"[RAG] Embedding 失败（{where}，第 {attempt}/{_RETRY} 次）：{e}；"
                f"{wait:.1f}s 后重试"
            )
            time.sleep(wait)
    assert last is not None
    raise last


def embed(text: str) -> np.ndarray:
    try:
        response = _embed_with_retry([_clean(text)], where="单条")
    except Exception as e:
        raise RuntimeError(
            f"Embedding 调用失败（检查网络 / Key / 模型名 {EMBEDDING_MODEL}）：{e}"
        ) from e
    return np.array(response.data[0].embedding, dtype="float32")


def embed_batch(texts: list[str], batch_size: int = 10) -> np.ndarray:
    if not texts:
        raise ValueError("embed_batch: 文本列表为空")

    batch_size = max(1, min(batch_size, 10))
    all_vectors: list[list[float]] = []
    total = len(texts)
    t0 = time.perf_counter()

    for start in range(0, total, batch_size):
        batch = texts[start : start + batch_size]
        cleaned = [_clean(t) for t in batch]
        label = f"{start}-{min(start + batch_size, total)}/{total}"
        try:
            response = _embed_with_retry(cleaned, where=label)
        except Exception as e:
            # 整批不行：逐条重试，避免一张坏块拖死整库
            logger.warning(f"[RAG] 批次 {label} 仍失败，改为逐条：{e}")
            response_data = []
            for i, one in enumerate(cleaned):
                try:
                    resp = _embed_with_retry([one], where=f"{start + i}/{total}")
                    response_data.append(resp.data[0])
                except Exception as e2:
                    preview = one[:80].replace("\n", " ")
                    raise RuntimeError(
                        f"Embedding 批量调用失败（已完成 {start + i}/{total}，"
                        f"预览 {preview!r}）：{e2}"
                    ) from e2
            for item in response_data:
                all_vectors.append(item.embedding)
        else:
            ordered = sorted(response.data, key=lambda x: x.index)
            for item in ordered:
                all_vectors.append(item.embedding)

        done = min(start + batch_size, total)
        elapsed = time.perf_counter() - t0
        speed = done / elapsed if elapsed > 0 else 0
        eta = (total - done) / speed if speed > 0 else 0
        logger.info(
            f"[RAG] Embedding 进度 {done}/{total} "
            f"（{speed:.1f} 条/s，预计剩余 {eta:.0f}s）"
        )
        # 轻微限速，降低云端限流 / 内部错误概率
        time.sleep(0.15)

    return np.array(all_vectors, dtype="float32")
