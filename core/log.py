# 日志配置：只在入口（CLI / Web）调用一次，库代码一律用
# logger = logging.getLogger(__name__)，不直接 print
from __future__ import annotations

import logging
import sys

# 第三方库噪音：httpx 每请求一行 INFO、jieba 自带 handler 刷 DEBUG 分词日志
_QUIET_LOGGERS = ("httpx", "httpcore", "openai", "urllib3", "dashscope", "jieba")


class _Formatter(logging.Formatter):
    """INFO 走状态行样式；WARNING 以上才带级别，避免聊天界面被前缀刷屏。"""

    def format(self, record: logging.LogRecord) -> str:
        msg = record.getMessage()
        if record.levelno <= logging.INFO:
            return msg
        if record.levelno == logging.WARNING:
            return f"[警告] {msg}"
        return f"[{record.levelname}] {record.name}: {msg}"


class _FlushHandler(logging.StreamHandler):
    """写完即 flush，避免 stdout/stderr 缓冲导致和 input() 提示粘在一行。"""

    def emit(self, record: logging.LogRecord) -> None:
        super().emit(record)
        self.flush()


def setup_logging(level: int = logging.INFO) -> None:
    # INFO → stdout：PyCharm Run 不会把正常状态标成红色错误
    # WARNING+ → stderr：真正的问题才进错误流
    out = _FlushHandler(sys.stdout)
    out.setLevel(logging.DEBUG)
    out.addFilter(lambda r: r.levelno < logging.WARNING)
    out.setFormatter(_Formatter())

    err = _FlushHandler(sys.stderr)
    err.setLevel(logging.WARNING)
    err.setFormatter(_Formatter())

    root = logging.getLogger()
    root.handlers[:] = [out, err]
    root.setLevel(level)

    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
