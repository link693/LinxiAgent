# 图片编码：本地路径 / data URL → OpenAI 兼容的 image_url 部件
from __future__ import annotations

import base64
import mimetypes
import re
from pathlib import Path

_DATA_URL_RE = re.compile(r"^data:(image/[\w.+-]+);base64,(.+)$", re.I | re.S)
_AT_PATH = re.compile(r'@("([^"]+)"|(\S+))')


def to_data_url(source: str | Path) -> str:
    """本地路径或已有 data URL → data:image/...;base64,..."""
    text = str(source).strip()
    if text.startswith("data:image/"):
        if not _DATA_URL_RE.match(text):
            raise ValueError("无效的图片 data URL")
        return text

    path = Path(text.strip("\"'"))
    if not path.is_file():
        raise FileNotFoundError(f"图片不存在：{path}")
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    if not mime.startswith("image/"):
        raise ValueError(f"不是图片文件：{path}")
    raw = path.read_bytes()
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("图片过大（限制 8MB）")
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_user_content(
    text: str,
    image_sources: list[str | Path] | None = None,
) -> str | list[dict]:
    """无图返回纯文本；有图返回多模态 content 数组。"""
    text = (text or "").strip()
    urls: list[str] = []
    for src in image_sources or []:
        urls.append(to_data_url(src))
    if not urls:
        return text
    if not text:
        text = "请根据图片回答问题。"
    parts: list[dict] = [{"type": "text", "text": text}]
    for url in urls:
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


def content_to_display_text(content: object) -> str:
    """历史展示用：多模态 content → 可读文本。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts: list[str] = []
        n_img = 0
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                t = str(part.get("text") or "").strip()
                if t:
                    texts.append(t)
            elif part.get("type") == "image_url":
                n_img += 1
        body = "\n".join(texts)
        if n_img:
            tag = f"[图片×{n_img}]" if n_img > 1 else "[图片]"
            return f"{body}\n{tag}".strip() if body else tag
        return body
    return str(content).strip()


def parse_cli_images(user: str) -> tuple[str, list[str]]:
    """解析 CLI：`/img path 问题` 或正文中的 `@path`。"""
    text = user.strip()
    images: list[str] = []

    low = text.lower()
    if low in {"/img", "/image"}:
        raise ValueError('用法：/img <图片路径> [问题]，例如 /img shot.png 这是什么题')
    if low.startswith("/img ") or low.startswith("/image "):
        rest = text.split(maxsplit=1)[1].strip() if " " in text else ""
        if not rest:
            return "", []
        # /img "a b.png" 其余为问题  或  /img a.png 问题...
        if rest.startswith('"'):
            m = re.match(r'"([^"]+)"\s*(.*)$', rest, re.S)
            if not m:
                raise ValueError('用法：/img "图片路径" [问题]')
            images.append(m.group(1))
            return m.group(2).strip(), images
        parts = rest.split(maxsplit=1)
        images.append(parts[0])
        return (parts[1].strip() if len(parts) > 1 else ""), images

    for m in _AT_PATH.finditer(text):
        images.append(m.group(2) or m.group(3))
    cleaned = _AT_PATH.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, images


def message_has_image(messages: list[dict]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False
