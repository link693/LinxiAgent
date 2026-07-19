# PDF 提取过滤：不依赖真实 PDF / OCR
from LinxiAgent.rag.pdf_extract import (
    Block,
    apply_single_file_filters,
    compute_cross_file_noise,
    merge_broken_lines,
    normalize_line,
)


def _blk(text: str, page: int = 0, y0: float = 100, y1: float = 120) -> Block:
    return Block(
        text=text,
        x0=10,
        y0=y0,
        x1=200,
        y1=y1,
        page=page,
        page_w=400,
        page_h=600,
    )


def test_normalize_line():
    assert normalize_line("  a   b  ") == "a b"


def test_page_number_and_watermark_filtered():
    # 水印短行出现在 >50% 页；页码块删除；每页正文不同以免误伤
    pages = []
    for i in range(10):
        pages.append(
            [
                _blk("重复水印行", page=i, y0=300, y1=320),
                _blk(f"{i + 1}", page=i, y0=580, y1=595),
                _blk(f"这是第{i}页正文内容足够长的一行文字。", page=i, y0=200, y1=220),
            ]
        )
    out = apply_single_file_filters(pages)
    flat = "\n".join(b.text for page in out for b in page)
    assert "重复水印行" not in flat
    assert "这是第0页正文内容足够长的一行文字。" in flat


def test_header_footer_by_edge_frequency():
    pages = []
    for i in range(10):
        pages.append(
            [
                _blk("章节页眉标题", page=i, y0=5, y1=20),
                _blk(f"正文段落内容在第{i}页这里。", page=i, y0=200, y1=220),
            ]
        )
    out = apply_single_file_filters(pages)
    flat = "\n".join(b.text for page in out for b in page)
    assert "章节页眉标题" not in flat
    assert "正文段落内容在第0页这里。" in flat


def test_noise_patterns():
    pages = [[_blk("请关注某某渠道获取更新", page=0), _blk("正常技术正文内容。", page=0)]]
    out = apply_single_file_filters(pages, noise_patterns=[r".*关注.*"])
    flat = "\n".join(b.text for page in out for b in page)
    assert "关注" not in flat
    assert "正常技术正文内容。" in flat


def test_cross_file_noise_needs_three_files():
    lines = [["推广长文案ABC123"], ["推广长文案ABC123"]]
    assert compute_cross_file_noise(lines) == set()

    lines3 = [
        ["推广长文案ABC123", "独有A"],
        ["推广长文案ABC123", "独有B"],
        ["推广长文案ABC123", "独有C"],
    ]
    noise = compute_cross_file_noise(lines3)
    assert "推广长文案ABC123" in noise
    assert "独有A" not in noise


def test_merge_broken_lines_keeps_code():
    text = "这是上一行没有句号\n继续接上\n\nif (a < b) {\n  return a;\n}\n"
    out = merge_broken_lines(text)
    assert "这是上一行没有句号继续接上" in out.replace(" ", "")
    assert "if (a < b) {" in out
    assert "return a;" in out
