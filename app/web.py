# Web 入口：只调用现有 Agent / history，不改后端逻辑
from __future__ import annotations

import io
from contextlib import redirect_stdout
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from LinxiAgent.agent import Agent
from LinxiAgent.agent import history as hist
from LinxiAgent.agent.media import content_to_display_text
from LinxiAgent.rag import build_index

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
INDEX = WEB_DIR / "index.html"

app = FastAPI(title="Linxi Agent")
app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")


class ChatIn(BaseModel):
    message: str = ""
    session_id: str | None = None
    images: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _need_text_or_image(self) -> ChatIn:
        if not (self.message or "").strip() and not self.images:
            raise ValueError("请输入文字或附带图片")
        return self


class NewSessionIn(BaseModel):
    title: str = "新对话"


class RenameIn(BaseModel):
    title: str = Field(min_length=1)


def _extract_images(content: object) -> list[str]:
    if not isinstance(content, list):
        return []
    urls: list[str] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "image_url":
            continue
        url = (part.get("image_url") or {}).get("url")
        if isinstance(url, str) and url.startswith("data:image/"):
            urls.append(url)
    return urls


def _display_messages(session_id: str) -> list[dict]:
    raw = hist.load_messages(session_id) or []
    out = []
    for m in raw:
        role = m.get("role")
        content = m.get("content")
        text = content_to_display_text(content)
        # 跳过工具调用中间轮，避免把 Thought 草稿显示成回答
        if m.get("tool_calls"):
            continue
        if role not in {"user", "assistant"} or not text:
            continue
        if text.lstrip().startswith(("Thought", "Action", "Observation")):
            continue
        item: dict = {"role": role, "content": text}
        imgs = _extract_images(content)
        if imgs:
            item["images"] = imgs
        out.append(item)
    return out


@app.on_event("startup")
def _startup() -> None:
    # 建索引时的打印不影响接口
    with redirect_stdout(io.StringIO()):
        build_index()


@app.get("/")
def home():
    return FileResponse(INDEX)


@app.get("/api/sessions")
def api_sessions():
    return {
        "current_id": hist.current_session_id(),
        "sessions": hist.list_sessions(),
    }


@app.post("/api/sessions")
def api_new_session(body: NewSessionIn):
    sid = hist.create_session(body.title.strip() or "新对话")
    return {"id": sid, "sessions": hist.list_sessions()}


@app.post("/api/sessions/{session_id}/switch")
def api_switch(session_id: str):
    if not hist.switch_session(session_id):
        raise HTTPException(404, "会话不存在")
    return {
        "id": session_id,
        "messages": _display_messages(session_id),
        "session": hist.get_session(session_id),
    }


@app.get("/api/sessions/{session_id}/messages")
def api_messages(session_id: str):
    if not hist.get_session(session_id):
        raise HTTPException(404, "会话不存在")
    return {"messages": _display_messages(session_id)}


@app.post("/api/sessions/{session_id}/clear")
def api_clear(session_id: str):
    if not hist.get_session(session_id):
        raise HTTPException(404, "会话不存在")
    with redirect_stdout(io.StringIO()):
        agent = Agent(session_id=session_id, persist=True, load_history=True)
        agent.clear_history()
    return {"ok": True, "messages": []}


@app.post("/api/sessions/{session_id}/rename")
def api_rename(session_id: str, body: RenameIn):
    if not hist.rename_session(session_id, body.title.strip()):
        raise HTTPException(404, "会话不存在")
    return {"ok": True, "session": hist.get_session(session_id)}


@app.delete("/api/sessions/{session_id}")
def api_delete(session_id: str):
    if not hist.delete_session(session_id):
        raise HTTPException(404, "会话不存在")
    current = hist.current_session_id() or hist.create_session("新对话")
    return {"current_id": current, "sessions": hist.list_sessions()}


@app.post("/api/chat")
def api_chat(body: ChatIn):
    sid = body.session_id or hist.ensure_current_session()
    if body.session_id and not hist.get_session(body.session_id):
        raise HTTPException(404, "会话不存在")

    # 吞掉 Agent 控制台打印，前端只拿返回的最终回答
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            agent = Agent(session_id=sid, persist=True, load_history=True)
            answer = agent.chat(
                body.message.strip(),
                images=body.images or None,
            )
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(400, str(e)) from e

    return {
        "session_id": agent.session_id,
        "answer": answer,
        "session": hist.get_session(agent.session_id),
        "sessions": hist.list_sessions(),
    }


def main() -> None:
    import uvicorn

    from LinxiAgent.core.log import setup_logging

    setup_logging()
    uvicorn.run(
        "LinxiAgent.app.web:app",
        host="127.0.0.1",
        port=7860,
        reload=False,
    )


if __name__ == "__main__":
    main()
