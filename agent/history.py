# 多会话历史：新建 / 列表 / 切换 / 删除
from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any

from LinxiAgent.core.config import PKG_DIR, load_config

logger = logging.getLogger(__name__)


def sessions_dir() -> Path:
    cfg = load_config()
    # 默认与 storage 分开，避免 rebuild 清索引时误伤会话
    raw = cfg.get("SESSIONS_DIR", "sessions")
    path = Path(raw)
    if not path.is_absolute():
        path = PKG_DIR / path

    # 兼容旧路径 storage/sessions → sessions/
    legacy = PKG_DIR / "storage" / "sessions"
    if path.resolve() != legacy.resolve() and legacy.exists():
        if not path.exists():
            import shutil

            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(legacy), str(path))
            logger.info(f"[历史] 会话目录已迁移：{legacy} → {path}")
        elif not any(path.iterdir()) and any(legacy.iterdir()):
            import shutil

            for item in legacy.iterdir():
                shutil.move(str(item), str(path / item.name))
            logger.info(f"[历史] 已合并旧会话文件到：{path}")

    return path


def _meta_path() -> Path:
    return sessions_dir() / "meta.json"


def _session_file(session_id: str) -> Path:
    return sessions_dir() / f"{session_id}.json"


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _empty_meta() -> dict[str, Any]:
    return {"current_id": None, "sessions": []}


def _read_meta() -> dict[str, Any]:
    path = _meta_path()
    if not path.exists():
        return _empty_meta()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return _empty_meta()
    if "sessions" not in data:
        data["sessions"] = []
    return data


def _write_meta(meta: dict[str, Any]) -> None:
    root = sessions_dir()
    root.mkdir(parents=True, exist_ok=True)
    _meta_path().write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _tool_calls_to_dict(tool_calls: Any) -> list[dict]:
    result = []
    for tc in tool_calls or []:
        if isinstance(tc, dict):
            result.append(tc)
            continue
        result.append(
            {
                "id": tc.id,
                "type": getattr(tc, "type", "function"),
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
        )
    return result


def message_to_dict(msg: Any) -> dict[str, Any]:
    if isinstance(msg, dict):
        item: dict[str, Any] = {
            "role": msg.get("role"),
            "content": msg.get("content"),
        }
        if msg.get("tool_calls"):
            item["tool_calls"] = _tool_calls_to_dict(msg["tool_calls"])
        if msg.get("tool_call_id"):
            item["tool_call_id"] = msg["tool_call_id"]
        if msg.get("name"):
            item["name"] = msg["name"]
        return item

    item = {"role": msg.role, "content": msg.content}
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        item["tool_calls"] = _tool_calls_to_dict(tool_calls)
    return item


def _guess_title(messages: list[Any]) -> str:
    for m in messages:
        d = message_to_dict(m)
        if d.get("role") == "user" and d.get("content"):
            text = str(d["content"]).strip().replace("\n", " ")
            return text[:24] + ("…" if len(text) > 24 else "")
    return "新对话"


def list_sessions() -> list[dict[str, Any]]:
    return list(_read_meta().get("sessions") or [])


def current_session_id() -> str | None:
    return _read_meta().get("current_id")


def get_session(session_id: str) -> dict[str, Any] | None:
    for s in list_sessions():
        if s.get("id") == session_id:
            return s
    return None


def load_messages(session_id: str) -> list[dict[str, Any]] | None:
    path = _session_file(session_id)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, list) or not data:
        return None
    if data[0].get("role") != "system":
        return None
    return data


def save_messages(session_id: str, messages: list[Any]) -> None:
    root = sessions_dir()
    root.mkdir(parents=True, exist_ok=True)
    payload = [message_to_dict(m) for m in messages]
    _session_file(session_id).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    meta = _read_meta()
    found = False
    for s in meta["sessions"]:
        if s["id"] == session_id:
            s["updated_at"] = _now()
            s["turns"] = sum(1 for m in payload if m.get("role") == "user")
            # 标题仍是默认「新对话」时，用首条用户消息更新
            if s.get("title") in {None, "", "新对话"}:
                s["title"] = _guess_title(payload)
            found = True
            break
    if not found:
        meta["sessions"].insert(
            0,
            {
                "id": session_id,
                "title": _guess_title(payload),
                "created_at": _now(),
                "updated_at": _now(),
                "turns": sum(1 for m in payload if m.get("role") == "user"),
            },
        )
    meta["current_id"] = session_id
    # 最近更新的排前面
    meta["sessions"].sort(key=lambda x: x.get("updated_at", ""), reverse=True)
    _write_meta(meta)


def create_session(title: str = "新对话") -> str:
    session_id = uuid.uuid4().hex[:8]
    meta = _read_meta()
    meta["sessions"].insert(
        0,
        {
            "id": session_id,
            "title": title.strip() or "新对话",
            "created_at": _now(),
            "updated_at": _now(),
            "turns": 0,
        },
    )
    meta["current_id"] = session_id
    _write_meta(meta)
    # 先写空文件占位（仅 system 由 Agent 填）
    _session_file(session_id).write_text("[]", encoding="utf-8")
    return session_id


def switch_session(session_id: str) -> bool:
    if not get_session(session_id):
        return False
    meta = _read_meta()
    meta["current_id"] = session_id
    _write_meta(meta)
    return True


def switch_by_index(index: int) -> str | None:
    """index 从 1 开始，对应 list 顺序。"""
    sessions = list_sessions()
    if index < 1 or index > len(sessions):
        return None
    sid = sessions[index - 1]["id"]
    switch_session(sid)
    return sid


def delete_session(session_id: str) -> bool:
    meta = _read_meta()
    before = len(meta["sessions"])
    meta["sessions"] = [s for s in meta["sessions"] if s.get("id") != session_id]
    if len(meta["sessions"]) == before:
        return False

    path = _session_file(session_id)
    if path.exists():
        path.unlink()

    if meta.get("current_id") == session_id:
        meta["current_id"] = meta["sessions"][0]["id"] if meta["sessions"] else None
    _write_meta(meta)
    return True


def delete_by_index(index: int) -> str | None:
    sessions = list_sessions()
    if index < 1 or index > len(sessions):
        return None
    sid = sessions[index - 1]["id"]
    delete_session(sid)
    return sid


def rename_session(session_id: str, title: str) -> bool:
    meta = _read_meta()
    for s in meta["sessions"]:
        if s["id"] == session_id:
            s["title"] = title.strip() or s["title"]
            s["updated_at"] = _now()
            _write_meta(meta)
            return True
    return False


def ensure_current_session() -> str:
    """保证有一个当前会话；没有则新建。兼容旧的单文件历史。"""
    meta = _read_meta()
    if meta.get("current_id") and get_session(meta["current_id"]):
        return meta["current_id"]
    if meta.get("sessions"):
        sid = meta["sessions"][0]["id"]
        meta["current_id"] = sid
        _write_meta(meta)
        return sid

    # 迁移旧版 chat_history.json（若存在）
    legacy = PKG_DIR / "storage" / "chat_history.json"
    sid = create_session("迁移的旧对话")
    if legacy.exists():
        try:
            data = json.loads(legacy.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                _session_file(sid).write_text(
                    json.dumps(data, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                save_messages(sid, data)  # 刷新 meta turns/title
        except (json.JSONDecodeError, OSError):
            pass
    return sid


def format_session_list(current_id: str | None = None) -> str:
    sessions = list_sessions()
    if not sessions:
        return "（暂无会话）"
    current_id = current_id or current_session_id()
    lines = []
    for i, s in enumerate(sessions, start=1):
        mark = "*" if s["id"] == current_id else " "
        lines.append(
            f"{mark} {i}. [{s['id']}] {s.get('title', '未命名')}"
            f"  · {s.get('turns', 0)} 轮 · {s.get('updated_at', '')}"
        )
    return "\n".join(lines)
