"""核心模块：配置与 LLM。"""

from LinxiAgent.core.config import CONFIG_PATH, PKG_DIR, load_config
from LinxiAgent.core.llm import CHAT_MODEL, EMBEDDING_MODEL, client

__all__ = [
    "CONFIG_PATH",
    "PKG_DIR",
    "load_config",
    "CHAT_MODEL",
    "EMBEDDING_MODEL",
    "client",
]
