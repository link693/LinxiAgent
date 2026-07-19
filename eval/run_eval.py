# 检索命中率评测
#
# 评测集（questions.jsonl）每行一个 JSON：
#   {"question": "Redis 持久化有哪几种方式", "expect": ["RDB", "AOF"]}
# 命中判定：检索返回的任一 chunk 文本里出现任一 expect 关键词。
#
# 用法：
#   python -m LinxiAgent.eval.run_eval                 # 增强路径（默认配置：BM25+rerank）
#   python -m LinxiAgent.eval.run_eval --baseline      # 纯向量基线，用于前后对比
#   python -m LinxiAgent.eval.run_eval --no-rerank     # 只关 rerank
#   python -m LinxiAgent.eval.run_eval --file path/to/questions.jsonl
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from LinxiAgent.core.config import PKG_DIR
from LinxiAgent.rag import retrieve

DEFAULT_FILE = PKG_DIR / "eval" / "questions.jsonl"


def load_questions(path: Path) -> list[dict]:
    questions = []
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            item = json.loads(line)
            if not item.get("question") or not item.get("expect"):
                raise ValueError(
                    f"{path.name}:{lineno} 需要 question 和 expect 字段：{line[:60]}"
                )
            questions.append(item)
    if not questions:
        raise ValueError(f"评测集为空：{path}")
    return questions


def main() -> None:
    # Windows 控制台默认 GBK，打印内容可能含生僻字符
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="检索命中率评测")
    parser.add_argument("--file", default=str(DEFAULT_FILE), help="JSONL 评测集路径")
    parser.add_argument("--baseline", action="store_true", help="纯向量基线（关 BM25 和 rerank）")
    parser.add_argument("--no-bm25", action="store_true", help="只用向量召回")
    parser.add_argument("--no-rerank", action="store_true", help="不做 rerank 精排")
    args = parser.parse_args()

    use_bm25 = not (args.baseline or args.no_bm25)
    use_rerank = not (args.baseline or args.no_rerank)

    # 相对路径按当前工作目录解析（默认文件已是绝对路径）
    path = Path(args.file).resolve()
    questions = load_questions(path)

    if not use_bm25 and not use_rerank:
        mode = "基线（纯向量）"
    else:
        mode = f"增强（BM25={'开' if use_bm25 else '关'}, rerank={'开' if use_rerank else '关'}）"
    print(f"评测集：{path}（{len(questions)} 题）")
    print(f"模式：{mode}\n")

    hits = 0
    for i, item in enumerate(questions, 1):
        results = retrieve(item["question"], use_bm25=use_bm25, use_rerank=use_rerank)
        texts = "\n".join(h["text"] for h in results)
        ok = bool(results) and any(kw in texts for kw in item["expect"])
        hits += ok
        tag = "HIT " if ok else "MISS"
        chunks = ",".join(f"#{h['chunk_id']}" for h in results) or "无结果"
        print(f"[{tag}] {i:>2}/{len(questions)} {item['question']}  ->  {chunks}")

    rate = hits / len(questions) * 100
    print(f"\n命中率：{hits}/{len(questions)} = {rate:.1f}%  （{mode}）")


if __name__ == "__main__":
    main()
