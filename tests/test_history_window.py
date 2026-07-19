# 历史截断：发送窗口 = system + 最近 N 轮，切口必须落在 user 边界
import LinxiAgent.agent.agent as m


def _agent_with(messages):
    fake = m.Agent.__new__(m.Agent)
    fake.messages = messages
    return fake


def _msgs(n_rounds):
    msgs = [{"role": "system", "content": "s"}]
    for i in range(1, n_rounds + 1):
        msgs.append({"role": "user", "content": f"u{i}"})
        msgs.append({"role": "assistant", "content": f"a{i}"})
    return msgs


def test_under_limit_keeps_all(monkeypatch):
    monkeypatch.setattr(m, "MAX_HISTORY_ROUNDS", 10)
    assert len(_agent_with(_msgs(3))._api_messages()) == 7


def test_cut_lands_on_user_boundary(monkeypatch):
    monkeypatch.setattr(m, "MAX_HISTORY_ROUNDS", 2)
    out = _agent_with(_msgs(4))._api_messages()
    assert out[0]["role"] == "system"
    assert out[1] == {"role": "user", "content": "u3"}
    assert len(out) == 5


def test_tool_sequence_not_broken(monkeypatch):
    monkeypatch.setattr(m, "MAX_HISTORY_ROUNDS", 1)
    msgs = _msgs(1) + [
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "tool_call_id": "t1", "content": "obs"},
        {"role": "assistant", "content": "a2"},
    ]
    out = _agent_with(msgs)._api_messages()
    assert [x["role"] for x in out] == ["system", "user", "assistant", "tool", "assistant"]


def test_disabled_when_not_positive(monkeypatch):
    monkeypatch.setattr(m, "MAX_HISTORY_ROUNDS", 0)
    assert len(_agent_with(_msgs(5))._api_messages()) == 11
