# 多模态消息组装与 CLI 解析
from __future__ import annotations

import base64
from pathlib import Path

import pytest

from LinxiAgent.agent.media import (
    build_user_content,
    content_to_display_text,
    message_has_image,
    parse_cli_images,
    to_data_url,
)


def test_build_user_content_text_only():
    assert build_user_content("你好") == "你好"
    assert build_user_content("  ") == ""


def test_build_user_content_with_data_url():
    url = "data:image/png;base64,AAAA"
    parts = build_user_content("这是啥", [url])
    assert isinstance(parts, list)
    assert parts[0] == {"type": "text", "text": "这是啥"}
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"] == url


def test_build_user_content_image_only_default_prompt():
    url = "data:image/jpeg;base64,BBBB"
    parts = build_user_content("", [url])
    assert parts[0]["text"] == "请根据图片回答问题。"


def test_to_data_url_from_file(tmp_path: Path):
    raw = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
    p = tmp_path / "a.png"
    p.write_bytes(raw)
    url = to_data_url(p)
    assert url.startswith("data:image/png;base64,")
    b64 = url.split(",", 1)[1]
    assert base64.b64decode(b64) == raw


def test_parse_cli_img_and_at():
    text, imgs = parse_cli_images('/img "C:\\a b.png" 这是什么')
    assert imgs == [r"C:\a b.png"]
    assert text == "这是什么"

    text, imgs = parse_cli_images("/img shot.png 解释一下")
    assert imgs == ["shot.png"]
    assert text == "解释一下"

    text, imgs = parse_cli_images('看看 @"./pic.jpg" 和这段代码')
    assert imgs == ["./pic.jpg"]
    assert "看看" in text and "代码" in text
    assert "@" not in text


def test_display_and_has_image():
    content = [
        {"type": "text", "text": "题目"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}},
    ]
    assert content_to_display_text(content) == "题目\n[图片]"
    assert message_has_image([{"role": "user", "content": content}])
    assert not message_has_image([{"role": "user", "content": "纯文本"}])
