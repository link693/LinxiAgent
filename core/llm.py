# 核心层：大模型客户端
from __future__ import annotations

from openai import OpenAI

from LinxiAgent.core.config import load_config

_cfg = load_config()

CHAT_MODEL = _cfg["CHAT_MODEL"]
EMBEDDING_MODEL = _cfg["EMBEDDING_MODEL"]

# 发送给模型的历史最多保留最近 N 轮（<=0 表示不截断）
MAX_HISTORY_ROUNDS = int(_cfg.get("MAX_HISTORY_ROUNDS", 10))

# 检索前是否用对话历史改写查询（指代消解）
REWRITE_QUERY = str(_cfg.get("REWRITE_QUERY", "true")).lower() == "true"

client = OpenAI(
    api_key=_cfg["DASHSCOPE_API_KEY"],
    base_url=_cfg["BASE_URL"],
    timeout=60.0,  # 避免云端卡住时一直挂死
    max_retries=2,
)
