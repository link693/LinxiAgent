# 核心层：配置
from __future__ import annotations

import json
from pathlib import Path

# LinxiAgent/ 包根目录（.config / data / storage 所在处）
PKG_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = PKG_DIR / ".config"


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"找不到配置文件：{CONFIG_PATH}\n"
            f"请复制 LinxiAgent/.config.example 为 .config，并填入 Key。"
        )

    with CONFIG_PATH.open(encoding="utf-8-sig") as f:
        cfg = json.load(f)

    key = str(cfg.get("DASHSCOPE_API_KEY", "")).strip()
    if not key or key.startswith("请填入"):
        raise ValueError(
            "请在 LinxiAgent/.config 里填写有效的 DASHSCOPE_API_KEY（通义千问 Key）。"
        )

    return cfg
