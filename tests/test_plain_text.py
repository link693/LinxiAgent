# CLI 纯文本显示：Markdown 剥离
from LinxiAgent.agent.agent import _plain_line


def test_heading_stripped():
    assert _plain_line("### 1. 整体架构") == "1. 整体架构"


def test_bold_and_italic_stripped():
    assert _plain_line("最常用的是 **InnoDB** 引擎") == "最常用的是 InnoDB 引擎"
    assert _plain_line("普通 *斜体* 段落") == "普通 斜体 段落"


def test_bullet_normalized():
    assert _plain_line("* 连接层") == "- 连接层"
    assert _plain_line("  - 嵌套项") == "  - 嵌套项"
    assert _plain_line("+ 加号项") == "- 加号项"


def test_inline_code_stripped():
    assert _plain_line("通过 `Redo Log` 保证持久性") == "通过 Redo Log 保证持久性"


def test_plain_text_unchanged():
    assert _plain_line("没有格式的普通句子") == "没有格式的普通句子"
