# 请求级结构化 trace：每次对话往 storage/traces.jsonl 落一行 JSON
# 记录：轮次结构、每次 LLM 调用的耗时与 token、每次工具调用的入参与耗时
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from LinxiAgent.core.config import PKG_DIR, load_config

_cfg = load_config()

ENABLED = str(_cfg.get("TRACE_ENABLED", "true")).lower() == "true"


def _trace_file() -> Path:
    d = Path(str(_cfg.get("STORAGE_DIR", "storage")))
    if not d.is_absolute():
        d = PKG_DIR / d
    d.mkdir(parents=True, exist_ok=True)
    return d / "traces.jsonl"


class Trace:
    """一次 chat() 请求的追踪。"""

    def __init__(self, session_id: str, user_input: str) -> None:
        self._t0 = time.perf_counter()
        self.rec: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session_id": session_id,
            "user": user_input,
            "rounds": [],
            "answer_len": 0,
            "total_ms": 0,
        }

    def llm_call(self, latency_ms: int, usage: Any = None, purpose: str = "decision") -> None:
        entry: dict[str, Any] = {"type": "llm", "purpose": purpose, "ms": latency_ms}
        if usage is not None:
            entry["prompt_tokens"] = getattr(usage, "prompt_tokens", None)
            entry["completion_tokens"] = getattr(usage, "completion_tokens", None)
        self.rec["rounds"].append(entry)

    def tool_call(self, name: str, args: dict, latency_ms: int, result: str) -> None:
        self.rec["rounds"].append(
            {
                "type": "tool",
                "name": name,
                "args": args,
                "ms": latency_ms,
                "result_len": len(str(result)),
            }
        )

    def finish(self, answer: str) -> None:
        self.rec["answer_len"] = len(answer)
        self.rec["total_ms"] = int((time.perf_counter() - self._t0) * 1000)
        try:
            with _trace_file().open("a", encoding="utf-8") as f:
                f.write(json.dumps(self.rec, ensure_ascii=False) + "\n")
        except Exception:
            pass  # trace 写不进去不影响对话


def new_trace(session_id: str, user_input: str) -> Trace | None:
    if not ENABLED:
        return None
    return Trace(session_id, user_input)
