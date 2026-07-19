# 结构化 trace：字段完整性与开关
import json

import LinxiAgent.core.trace as trace


def test_trace_record_fields(tmp_path, monkeypatch):
    out = tmp_path / "traces.jsonl"
    monkeypatch.setattr(trace, "_trace_file", lambda: out)

    t = trace.Trace("sess1", "测试问题")

    class Usage:
        prompt_tokens = 120
        completion_tokens = 30

    t.llm_call(150, Usage())
    t.tool_call("search_knowledge", {"query": "RDB"}, 45, "检索结果")
    t.finish("最终回答")

    rec = json.loads(out.read_text(encoding="utf-8").strip())
    for key in ("ts", "session_id", "user", "rounds", "answer_len", "total_ms"):
        assert key in rec
    assert rec["session_id"] == "sess1"
    assert rec["answer_len"] == 4

    llm, tool = rec["rounds"]
    assert llm["type"] == "llm" and llm["prompt_tokens"] == 120
    assert tool["type"] == "tool" and tool["name"] == "search_knowledge"
    assert tool["args"] == {"query": "RDB"} and tool["result_len"] == 4


def test_new_trace_respects_enabled():
    if trace.ENABLED:
        assert trace.new_trace("s", "u") is not None
    else:
        assert trace.new_trace("s", "u") is None
