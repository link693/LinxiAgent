# Agent 主循环（对应 TinyAgent Agent.py）
from __future__ import annotations

import json
import re
import time
from typing import Any

from LinxiAgent.agent import history as hist
from LinxiAgent.agent.media import (
    build_user_content,
    content_to_display_text,
    message_has_image,
)
from LinxiAgent.core.llm import (
    CHAT_MODEL,
    MAX_HISTORY_ROUNDS,
    REWRITE_QUERY,
    VISION_MODEL,
    client,
)
from LinxiAgent.core.trace import Trace, new_trace
from LinxiAgent.tools import Tools

# CLI 显示用：把 Markdown 转成纯文本（历史中保留原文，web 端自行渲染）
_MD_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*")
_MD_BULLET = re.compile(r"^(\s*)[*\-+]\s+")
_MD_BOLD = re.compile(r"\*\*([^*]+)\*\*")
_MD_ITALIC = re.compile(r"(?<!\*)\*([^*\n]+)\*(?!\*)")
_MD_CODE = re.compile(r"`([^`]*)`")


def _plain_line(line: str) -> str:
    line = _MD_HEADING.sub("", line)
    line = _MD_BULLET.sub(r"\1- ", line)
    line = _MD_BOLD.sub(r"\1", line)
    line = _MD_ITALIC.sub(r"\1", line)
    line = _MD_CODE.sub(r"\1", line)
    return line


def _print_plain(text: str, **kwargs: Any) -> None:
    """按纯文本打印一段可能含 Markdown 的内容。"""
    print("\n".join(_plain_line(l) for l in text.split("\n")), **kwargs)


class Agent:
    def __init__(
        self,
        *,
        session_id: str | None = None,
        persist: bool = True,
        load_history: bool = True,
    ) -> None:
        self.tools = Tools()
        self.openai_tools = self.tools.to_openai_tools()
        self.persist = persist
        self._step = 0

        self.session_id = session_id or hist.ensure_current_session()
        hist.switch_session(self.session_id)

        system = {
            "role": "system",
            "content": self.tools.build_react_style_system_prompt(),
        }

        loaded = hist.load_messages(self.session_id) if load_history else None
        if loaded and loaded[0].get("role") == "system":
            loaded[0] = system
            self.messages: list[dict[str, Any]] = loaded
        else:
            self.messages = [system]
            self._persist()
        # 会话摘要由 CLI / Web 入口展示，避免 logger→stderr 在 IDE 里标红并和提示符粘行

    def _history_turns(self) -> int:
        return sum(1 for m in self.messages if m.get("role") == "user")

    def _persist(self) -> None:
        if self.persist:
            hist.save_messages(self.session_id, self.messages)

    def switch_to(self, session_id: str) -> bool:
        if not hist.switch_session(session_id):
            return False
        self.session_id = session_id
        system = {
            "role": "system",
            "content": self.tools.build_react_style_system_prompt(),
        }
        loaded = hist.load_messages(session_id)
        if loaded and loaded[0].get("role") == "system":
            loaded[0] = system
            self.messages = loaded
        else:
            self.messages = [system]
            self._persist()
        return True

    def new_session(self, title: str = "新对话") -> str:
        self._persist()
        sid = hist.create_session(title)
        self.switch_to(sid)
        return sid

    def clear_history(self) -> None:
        """清空当前会话内容，保留会话条目。"""
        self.messages = [
            {
                "role": "system",
                "content": self.tools.build_react_style_system_prompt(),
            }
        ]
        self._persist()

    def _log_react(
        self,
        thought: str,
        action: str = "",
        observation: str = "",
    ) -> None:
        self._step += 1
        print(f"\n--- ReAct step {self._step} ---")
        print(f"Thought: {thought}")
        if action:
            print(f"Action: {action}")
        if observation:
            print(f"Observation: {observation}")

    def _api_messages(self) -> list[dict[str, Any]]:
        """实际发给模型的消息：system + 最近 MAX_HISTORY_ROUNDS 轮。

        落盘历史保持完整，只在发送时截断，避免长会话超出上下文。
        切口必须落在 user 消息上，否则会截断 tool_calls/tool 序列导致 API 报错。
        """
        msgs = self.messages
        if (
            MAX_HISTORY_ROUNDS <= 0
            or not msgs
            or msgs[0].get("role") != "system"
        ):
            return msgs
        body = msgs[1:]  # 跳过 system
        seen = 0
        cut = 0
        for i in range(len(body) - 1, -1, -1):
            if body[i].get("role") == "user":
                seen += 1
                if seen == MAX_HISTORY_ROUNDS:
                    cut = i
                    break
        if not cut:
            return msgs
        return [msgs[0], *body[cut:]]

    def _rewrite_query(self, query: str, trace: Trace | None) -> str:
        """多轮对话时，先结合历史把检索词改写成独立查询（补全主语、消解指代）。"""
        if not REWRITE_QUERY:
            return query

        context = []
        for m in self.messages[-7:]:
            if m.get("role") not in {"user", "assistant"}:
                continue
            text = content_to_display_text(m.get("content"))
            if text:
                context.append({"role": m["role"], "content": text[:500]})
        # 首轮（只有当前这一问）没有上下文，不需要改写
        if sum(1 for m in context if m["role"] == "user") < 2:
            return query

        messages = [
            {
                "role": "system",
                "content": (
                    "你是查询改写助手。根据对话历史，把【待改写查询】改写成一条"
                    "独立、完整的检索查询（补全主语、消解指代）。"
                    "只输出改写后的查询本身，不要解释。"
                ),
            },
            *context,
            {"role": "user", "content": f"【待改写查询】{query}"},
        ]
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=messages,
                extra_body={"enable_thinking": False},
            )
            if trace:
                trace.llm_call(
                    int((time.perf_counter() - t0) * 1000),
                    getattr(resp, "usage", None),
                    purpose="rewrite",
                )
            rewritten = (resp.choices[0].message.content or "").strip()
            if rewritten:
                print(f"[检索改写] {query} -> {rewritten}")
                return rewritten
        except Exception:
            pass  # 改写失败就用原查询，不影响主流程
        return query

    def _chat_kwargs(self, *, stream: bool, tool_choice: str) -> dict:
        api_msgs = self._api_messages()
        model = VISION_MODEL if message_has_image(api_msgs) else CHAT_MODEL
        kwargs = {
            "model": model,
            "messages": api_msgs,
            "tools": self.openai_tools,
            "tool_choice": tool_choice,
            "stream": stream,
            "extra_body": {"enable_thinking": False},
        }
        if stream:
            # 让最后一个 chunk 带上 token 用量（供 trace 记录）
            kwargs["stream_options"] = {"include_usage": True}
        return kwargs

    def _stream_final(self, trace: Trace | None = None) -> str:
        print("\nFinal Answer: ", end="", flush=True)
        full_text = ""
        buf = ""  # 行缓冲：跨 chunk 的 Markdown 标记凑满一行再剥离打印

        try:
            t0 = time.perf_counter()
            response = client.chat.completions.create(
                **self._chat_kwargs(stream=True, tool_choice="none")
            )
            usage = None
            for chunk in response:
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                if not getattr(chunk, "choices", None):
                    continue
                delta = chunk.choices[0].delta
                if not delta:
                    continue
                piece = delta.content or ""
                if piece:
                    full_text += piece
                    buf += piece
                    while "\n" in buf:
                        line, buf = buf.split("\n", 1)
                        print(_plain_line(line), flush=True)
            if buf:
                print(_plain_line(buf), end="", flush=True)
            if trace:
                trace.llm_call(
                    int((time.perf_counter() - t0) * 1000), usage, purpose="final"
                )

            if not full_text.strip():
                t0 = time.perf_counter()
                response = client.chat.completions.create(
                    **self._chat_kwargs(stream=False, tool_choice="none")
                )
                if trace:
                    trace.llm_call(
                        int((time.perf_counter() - t0) * 1000),
                        getattr(response, "usage", None),
                        purpose="final",
                    )
                msg = response.choices[0].message
                full_text = (msg.content or "").strip()
                if full_text:
                    _print_plain(full_text, end="", flush=True)
        except Exception as e:
            # 网络/限流/Key 失效：写入一条占位回答，保证历史序列完整
            full_text = f"[调用模型失败：{e}]"
            print(full_text, end="", flush=True)

        self.messages.append({"role": "assistant", "content": full_text})
        self._persist()
        return full_text

    def chat(
        self,
        user_input: str,
        max_rounds: int = 3,
        *,
        images: list | None = None,
    ) -> str:
        preview = (user_input or "").strip() or ("[图片]" if images else "")
        trace = new_trace(self.session_id, preview)
        answer = ""
        try:
            answer = self._chat_impl(user_input, max_rounds, trace, images=images)
        finally:
            if trace:
                trace.finish(answer)
        return answer

    def _chat_impl(
        self,
        user_input: str,
        max_rounds: int,
        trace: Trace | None,
        *,
        images: list | None = None,
    ) -> str:
        content = build_user_content(user_input, images)
        if isinstance(content, str) and not content.strip():
            return "请输入问题，或附带图片（CLI: /img 路径 问题）。"
        self.messages.append({"role": "user", "content": content})
        self._step = 0
        if images:
            print(f"[多模态] 使用视觉模型 {VISION_MODEL}（含 {len(images)} 张图）")

        for _ in range(max_rounds):
            try:
                t0 = time.perf_counter()
                response = client.chat.completions.create(
                    **self._chat_kwargs(stream=False, tool_choice="auto")
                )
                if trace:
                    trace.llm_call(
                        int((time.perf_counter() - t0) * 1000),
                        getattr(response, "usage", None),
                    )
            except Exception as e:
                # 网络/限流/Key 失效：不崩 REPL；若还没产生工具调用，
                # 撤销刚追加的用户消息，避免历史里留下没有回答的一轮
                print(f"\n[错误] 调用模型失败：{e}")
                if self.messages and self.messages[-1].get("role") == "user":
                    self.messages.pop()
                return f"调用模型失败：{e}"

            msg = response.choices[0].message
            tool_calls = msg.tool_calls or []

            if not tool_calls:
                self._log_react("信息已足够，直接给出最终回答")
                text = (msg.content or "").strip()
                # 已有正常正文则直接用，避免再生成一遍变成“思考草稿”
                if text and not text.lstrip().startswith(("Thought", "Action", "Observation")):
                    print("\nFinal Answer: ", end="", flush=True)
                    _print_plain(text, end="", flush=True)
                    self.messages.append({"role": "assistant", "content": text})
                    self._persist()
                    return text
                return self._stream_final(trace)

            self.messages.append(
                {
                    "role": "assistant",
                    "content": None,  # 不把模型草稿写进历史，避免前端当成回答
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            for tc in tool_calls:
                name = tc.function.name

                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    # 模型偶尔输出非法 JSON：作为 Observation 喂回去让它重试
                    result = f"工具参数 JSON 解析失败：{e}。请重新生成合法 JSON 参数。"
                    self._log_react(
                        thought="模型输出的工具参数不是合法 JSON",
                        action=f"{name}(参数解析失败)",
                        observation=result,
                    )
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result,
                        }
                    )
                    continue

                self._log_react(
                    thought="需要调用工具获取信息",
                    action=f"{name}({json.dumps(args, ensure_ascii=False)})",
                )

                if name == "search_knowledge" and isinstance(args.get("query"), str):
                    args = {**args, "query": self._rewrite_query(args["query"], trace)}

                t0 = time.perf_counter()
                result = self.tools.dispatch(name, args)
                if trace:
                    trace.tool_call(
                        name, args, int((time.perf_counter() - t0) * 1000), str(result)
                    )
                print(f"Observation: {result}")

                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": str(result),
                    }
                )
            self._persist()

        self._log_react("达到最大工具轮数，基于已有信息作答")
        return self._stream_final(trace)
