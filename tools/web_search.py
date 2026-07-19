# 工具：谷歌搜索（Serper）
from __future__ import annotations

import requests

from LinxiAgent.core.config import load_config


def google_search(search_query: str) -> str:
    cfg = load_config()
    api_key = str(cfg.get("SERPER_API_KEY", "")).strip()
    if not api_key or api_key.startswith("你的"):
        return (
            "未配置 SERPER_API_KEY。请到 https://serper.dev/dashboard 申请，"
            "并写入 LinxiAgent/.config"
        )

    try:
        resp = requests.post(
            "https://google.serper.dev/search",
            headers={
                "X-API-KEY": api_key,
                "Content-Type": "application/json",
            },
            json={
                "q": search_query,
                "num": 3,
                "gl": "cn",
                "hl": "zh-cn",
            },
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException as e:
        return f"搜索请求失败：{e}"

    parts: list[str] = []

    answer_box = data.get("answerBox") or {}
    if answer_box.get("answer"):
        parts.append(str(answer_box["answer"]))
    elif answer_box.get("snippet"):
        parts.append(str(answer_box["snippet"]))

    for item in (data.get("organic") or [])[:3]:
        title = item.get("title", "")
        snippet = item.get("snippet", "")
        link = item.get("link", "")
        if snippet:
            parts.append(f"{title}\n{snippet}\n{link}".strip())

    if not parts:
        return "未找到有效搜索结果"
    return "\n\n".join(parts)
