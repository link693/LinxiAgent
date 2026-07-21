# 工具注册表：描述 + 分发（对应 TinyAgent tool.py）
from __future__ import annotations

from typing import Callable

from LinxiAgent.tools import knowledge, web_search


class Tools:
    def __init__(self) -> None:
        self.toolConfig = [
            {
                "name_for_human": "知识库检索",
                "name_for_model": "search_knowledge",
                "description_for_model": (
                    "从本地知识库（data 目录文档经切块检索）查找资料。"
                    "回答已入库的专业/课程内容时优先使用。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "检索关键词或问题",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name_for_human": "谷歌搜索",
                "name_for_model": "google_search",
                "description_for_model": (
                    "谷歌搜索：访问互联网、查百科、时事新闻、最新资料。"
                    "本地知识库没有、或需要实时信息时使用。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "search_query": {
                            "type": "string",
                            "description": "搜索关键词或短语",
                        },
                    },
                    "required": ["search_query"],
                },
            },
        ]

        self._handlers: dict[str, Callable[..., str]] = {
            "search_knowledge": knowledge.search_knowledge,
            "google_search": web_search.google_search,
        }

    def search_knowledge(self, query: str) -> str:
        return knowledge.search_knowledge(query)

    def google_search(self, search_query: str) -> str:
        return web_search.google_search(search_query)

    def to_openai_tools(self) -> list[dict]:
        tools = []
        for t in self.toolConfig:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name_for_model"],
                        "description": t["description_for_model"],
                        "parameters": t["parameters"],
                    },
                }
            )
        return tools

    def dispatch(self, name: str, arguments: dict) -> str:
        fn = self._handlers.get(name)
        if fn is None:
            return f"未知工具：{name}"
        try:
            return fn(**arguments)
        except TypeError as e:
            # 模型传错参数（缺失/多余）时把原因喂回去，让它自我纠正
            return f"工具参数错误：{e}。请核对参数名与必填项后重试。"
        except Exception as e:
            return f"工具执行失败：{e}"

    def build_react_style_system_prompt(self) -> str:
        lines = [
            f"- {t['name_for_model']}：{t['description_for_model']}"
            for t in self.toolConfig
        ]
        tool_list = "\n".join(lines)

        return f"""你是智能助手 Linxi。需要查资料时用 function calling 调用工具，不要在回复里手写 Action: 或 Thought:。

可用工具：
{tool_list}

规则：
- 本地知识库能回答的，优先 search_knowledge
- 需要联网、时事、百科、最新资料时，调用 google_search
- 用户消息可能含图片：请结合图片内容理解问题；图中是题目/截图时可先识图再必要时检索知识库
- 最终回答必须是给用户看的正文：用中文讲清楚，像导师一样
- 严禁在最终回答里输出 Thought / Action / Observation / 工具调用过程等字样"""
