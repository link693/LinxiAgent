# PDF 混合提取：文本层优先，低文本页才 OCR；统计驱动噪声过滤；落盘缓存
# 纯函数模块：不读项目 .config，由调用方注入参数
from __future__ import annotations

import argparse
import logging
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)

# —— 结构 / 质量阈值（通用，非领域词）——
_EDGE_RATIO = 0.10
_HEADER_FOOTER_PAGE_RATIO = 0.30
_WATERMARK_PAGE_RATIO = 0.50
_WATERMARK_LEN = (4, 20)  # 过长易误伤正文短句；水印/品牌名通常很短
_GARBLE_RATIO = 0.40
_DUP_LINE_MIN = 3
_HEAD_TAIL_PAGES = 3
_CROSS_FILE_MIN_FILES = 3
_CROSS_FILE_RATIO = 0.50
_CROSS_FILE_MIN_LEN = 6
_OCR_DPI = 150  # 200 太慢；150 对中文印刷体通常够用
_PROGRESS_EVERY = 25

_PAGE_NUM_RE = re.compile(
    r"^(?:第?\s*\d+\s*页?|\d+\s*/\s*\d+|[-–—]?\s*\d+\s*[-–—]?)$"
)
# 中英常见文字与标点；其余计为非常规（乱码启发式）
_NORMAL_EXTRA = set(
    "，。！？、；：“”‘’（）【】《》—…·"
    "-_/\\.,!?;:'\"()[]{}<>@#%&*+=|~`"
)


def _is_normal_char(c: str) -> bool:
    if c.isspace() or c.isalnum():
        return True
    o = ord(c)
    if 0x4E00 <= o <= 0x9FFF:  # CJK
        return True
    return c in _NORMAL_EXTRA
_TERMINATORS = set("。！？；：….!?;:\"\"''）】」》)")
_LIST_OR_HEADING = re.compile(
    r"^(?:"
    r"[#＊*•·\-–—]+|"
    r"\d+[\.、．)]|"
    r"[（(]?\d+[）)]|"
    r"[一二三四五六七八九十百千]+[、．.]|"
    r"[A-Za-z][\.、）)]"
    r")"
)
_CODE_MARKERS = set("{}()=;<>[]")


@dataclass
class Block:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float
    page: int
    page_w: float
    page_h: float


@dataclass
class ExtractStats:
    path: str
    pages: int = 0
    chars: int = 0
    ocr_pages: int = 0
    elapsed_sec: float = 0.0
    from_cache: bool = False


@dataclass
class ExtractResult:
    text: str
    stats: ExtractStats
    head_tail_lines: list[str] = field(default_factory=list)


def normalize_line(text: str) -> str:
    s = text.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def cache_path_for(pdf_path: Path, data_dir: Path, extracted_dir: Path) -> Path:
    rel = pdf_path.resolve().relative_to(data_dir.resolve())
    return extracted_dir / rel.with_suffix(".txt")


def is_cache_fresh(pdf_path: Path, cache_path: Path) -> bool:
    if not cache_path.is_file():
        return False
    return cache_path.stat().st_mtime >= pdf_path.stat().st_mtime


def _is_code_like(text: str) -> bool:
    if not text.strip():
        return False
    hits = sum(1 for c in text if c in _CODE_MARKERS)
    return hits / max(len(text), 1) >= 0.04 and hits >= 3


def _is_page_number(text: str) -> bool:
    return bool(_PAGE_NUM_RE.match(normalize_line(text)))


def _garble_ratio(text: str) -> float:
    if not text:
        return 0.0
    normal = sum(1 for c in text if _is_normal_char(c))
    return 1.0 - normal / len(text)


def _compile_patterns(patterns: Iterable[str] | None) -> list[re.Pattern[str]]:
    out: list[re.Pattern[str]] = []
    for p in patterns or []:
        p = str(p).strip()
        if not p:
            continue
        try:
            out.append(re.compile(p))
        except re.error as e:
            logger.warning(f"[PDF] 无效噪声正则已跳过 {p!r}: {e}")
    return out


# —— OCR（懒加载）——
_ocr_engine = None
_ocr_failed = False


def _get_ocr():
    global _ocr_engine, _ocr_failed
    if _ocr_failed:
        return None
    if _ocr_engine is not None:
        return _ocr_engine
    try:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
        return _ocr_engine
    except Exception as e:
        _ocr_failed = True
        logger.warning(f"[PDF] RapidOCR 不可用，低文本页将跳过 OCR：{e}")
        return None


def _ocr_page_pixmap(pix) -> str:
    engine = _get_ocr()
    if engine is None:
        return ""
    try:
        import numpy as np

        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
        if pix.n == 4:
            img = img[:, :, :3]
        result, _ = engine(img)
        if not result:
            return ""
        return "\n".join(str(item[1]) for item in result if len(item) > 1)
    except Exception as e:
        logger.warning(f"[PDF] OCR 页失败：{e}")
        return ""


def _page_blocks(page, page_idx: int) -> list[Block]:
    rect = page.rect
    w, h = float(rect.width), float(rect.height)
    blocks: list[Block] = []
    for item in page.get_text("blocks") or []:
        if len(item) < 5:
            continue
        x0, y0, x1, y1, text = item[0], item[1], item[2], item[3], item[4]
        # block_type==1 为图片
        if len(item) > 6 and item[6] == 1:
            continue
        text = (text or "").replace("\x00", "").strip()
        if not text:
            continue
        blocks.append(
            Block(
                text=text,
                x0=float(x0),
                y0=float(y0),
                x1=float(x1),
                y1=float(y1),
                page=page_idx,
                page_w=w,
                page_h=h,
            )
        )
    return blocks


def _extract_raw_pages(
    pdf_path: Path,
    *,
    ocr_enabled: bool,
    min_chars: int,
) -> tuple[list[list[Block]], int]:
    try:
        import fitz
    except ImportError as e:
        raise ImportError(
            "读取 PDF 需要安装 PyMuPDF：pip install pymupdf"
        ) from e

    doc = fitz.open(pdf_path)
    pages: list[list[Block]] = []
    ocr_count = 0
    total = doc.page_count
    name = pdf_path.name
    try:
        for i in range(total):
            page = doc.load_page(i)
            blocks = _page_blocks(page, i)
            char_count = sum(len(b.text) for b in blocks)
            if ocr_enabled and char_count < min_chars:
                try:
                    pix = page.get_pixmap(dpi=_OCR_DPI)
                    ocr_text = _ocr_page_pixmap(pix)
                    del pix
                    if ocr_text.strip():
                        rect = page.rect
                        blocks = [
                            Block(
                                text=ocr_text.strip(),
                                x0=0,
                                y0=0,
                                x1=float(rect.width),
                                y1=float(rect.height),
                                page=i,
                                page_w=float(rect.width),
                                page_h=float(rect.height),
                            )
                        ]
                        ocr_count += 1
                except Exception as e:
                    logger.warning(f"[PDF] 渲染/OCR 第 {i + 1} 页失败：{e}")
            pages.append(blocks)
            if (i + 1) % _PROGRESS_EVERY == 0 or (i + 1) == total:
                print(
                    f"  … {name}: {i + 1}/{total} 页 (OCR {ocr_count})",
                    flush=True,
                )
    finally:
        doc.close()
    return pages, ocr_count


def _collect_head_tail_lines(pages: list[list[Block]]) -> list[str]:
    n = len(pages)
    if n == 0:
        return []
    idxs = set(range(min(_HEAD_TAIL_PAGES, n)))
    idxs.update(range(max(0, n - _HEAD_TAIL_PAGES), n))
    lines: list[str] = []
    seen: set[str] = set()
    for i in sorted(idxs):
        for b in pages[i]:
            for raw in b.text.splitlines():
                norm = normalize_line(raw)
                if len(norm) < _CROSS_FILE_MIN_LEN:
                    continue
                if norm in seen:
                    continue
                seen.add(norm)
                lines.append(norm)
    return lines


def _filter_page_numbers(pages: list[list[Block]]) -> list[list[Block]]:
    out: list[list[Block]] = []
    for page_blocks in pages:
        kept = [b for b in page_blocks if not _is_page_number(b.text)]
        out.append(kept)
    return out


def _filter_headers_footers(pages: list[list[Block]]) -> list[list[Block]]:
    """边缘区域 + 跨页高频 → 页眉页脚。"""
    edge_counts: dict[str, int] = {}
    page_has: list[set[str]] = []
    for page_blocks in pages:
        present: set[str] = set()
        for b in page_blocks:
            if b.page_h <= 0:
                continue
            cy = (b.y0 + b.y1) / 2
            top = cy <= b.page_h * _EDGE_RATIO
            bot = cy >= b.page_h * (1 - _EDGE_RATIO)
            if not (top or bot):
                continue
            for raw in b.text.splitlines():
                norm = normalize_line(raw)
                if len(norm) < 2:
                    continue
                present.add(norm)
        page_has.append(present)
        for norm in present:
            edge_counts[norm] = edge_counts.get(norm, 0) + 1

    n = max(len(pages), 1)
    drop = {
        k
        for k, c in edge_counts.items()
        if c / n > _HEADER_FOOTER_PAGE_RATIO
    }
    if not drop:
        return pages

    result: list[list[Block]] = []
    for page_blocks in pages:
        kept: list[Block] = []
        for b in page_blocks:
            lines = [
                ln
                for ln in b.text.splitlines()
                if normalize_line(ln) not in drop
            ]
            text = "\n".join(lines).strip()
            if text:
                kept.append(
                    Block(
                        text=text,
                        x0=b.x0,
                        y0=b.y0,
                        x1=b.x1,
                        y1=b.y1,
                        page=b.page,
                        page_w=b.page_w,
                        page_h=b.page_h,
                    )
                )
        result.append(kept)
    return result


def _filter_watermarks(pages: list[list[Block]]) -> list[list[Block]]:
    """短行跨页高频 → 水印（任意位置）；以句号等收尾的不像水印。"""
    lo, hi = _WATERMARK_LEN
    counts: dict[str, int] = {}
    for page_blocks in pages:
        present: set[str] = set()
        for b in page_blocks:
            for raw in b.text.splitlines():
                norm = normalize_line(raw)
                if not (lo <= len(norm) <= hi):
                    continue
                if norm[-1] in _TERMINATORS:
                    continue
                present.add(norm)
        for norm in present:
            counts[norm] = counts.get(norm, 0) + 1

    n = max(len(pages), 1)
    drop = {k for k, c in counts.items() if c / n > _WATERMARK_PAGE_RATIO}
    if not drop:
        return pages

    result: list[list[Block]] = []
    for page_blocks in pages:
        kept: list[Block] = []
        for b in page_blocks:
            if _is_code_like(b.text):
                kept.append(b)
                continue
            lines = [
                ln
                for ln in b.text.splitlines()
                if normalize_line(ln) not in drop
            ]
            text = "\n".join(lines).strip()
            if text:
                kept.append(
                    Block(
                        text=text,
                        x0=b.x0,
                        y0=b.y0,
                        x1=b.x1,
                        y1=b.y1,
                        page=b.page,
                        page_w=b.page_w,
                        page_h=b.page_h,
                    )
                )
        result.append(kept)
    return result


def _filter_quality(pages: list[list[Block]]) -> list[list[Block]]:
    result: list[list[Block]] = []
    for page_blocks in pages:
        kept: list[Block] = []
        for b in page_blocks:
            if _garble_ratio(b.text) > _GARBLE_RATIO:
                continue
            if _is_code_like(b.text):
                kept.append(b)
                continue
            lines: list[str] = []
            for raw in b.text.splitlines():
                norm = normalize_line(raw)
                if len(norm) <= 2:
                    continue
                lines.append(raw.rstrip())
            text = "\n".join(lines).strip()
            if text:
                kept.append(
                    Block(
                        text=text,
                        x0=b.x0,
                        y0=b.y0,
                        x1=b.x1,
                        y1=b.y1,
                        page=b.page,
                        page_w=b.page_w,
                        page_h=b.page_h,
                    )
                )
        result.append(kept)
    return result


def _filter_duplicate_lines(pages: list[list[Block]]) -> list[list[Block]]:
    counts: dict[str, int] = {}
    for page_blocks in pages:
        for b in page_blocks:
            if _is_code_like(b.text):
                continue
            for raw in b.text.splitlines():
                norm = normalize_line(raw)
                if len(norm) < 4:
                    continue
                counts[norm] = counts.get(norm, 0) + 1

    drop = {k for k, c in counts.items() if c > _DUP_LINE_MIN}
    seen_kept: set[str] = set()
    result: list[list[Block]] = []
    for page_blocks in pages:
        kept: list[Block] = []
        for b in page_blocks:
            if _is_code_like(b.text):
                kept.append(b)
                continue
            lines: list[str] = []
            for raw in b.text.splitlines():
                norm = normalize_line(raw)
                if norm in drop:
                    if norm in seen_kept:
                        continue
                    seen_kept.add(norm)
                lines.append(raw.rstrip())
            text = "\n".join(lines).strip()
            if text:
                kept.append(
                    Block(
                        text=text,
                        x0=b.x0,
                        y0=b.y0,
                        x1=b.x1,
                        y1=b.y1,
                        page=b.page,
                        page_w=b.page_w,
                        page_h=b.page_h,
                    )
                )
        result.append(kept)
    return result


def _filter_patterns(
    pages: list[list[Block]], patterns: list[re.Pattern[str]]
) -> list[list[Block]]:
    if not patterns:
        return pages
    result: list[list[Block]] = []
    for page_blocks in pages:
        kept: list[Block] = []
        for b in page_blocks:
            lines: list[str] = []
            for raw in b.text.splitlines():
                norm = normalize_line(raw)
                if any(p.search(norm) for p in patterns):
                    continue
                lines.append(raw.rstrip())
            text = "\n".join(lines).strip()
            if text:
                kept.append(
                    Block(
                        text=text,
                        x0=b.x0,
                        y0=b.y0,
                        x1=b.x1,
                        y1=b.y1,
                        page=b.page,
                        page_w=b.page_w,
                        page_h=b.page_h,
                    )
                )
        result.append(kept)
    return result


def _filter_cross_file_noise(
    pages: list[list[Block]], noise_lines: set[str]
) -> list[list[Block]]:
    if not noise_lines:
        return pages
    result: list[list[Block]] = []
    for page_blocks in pages:
        kept: list[Block] = []
        for b in page_blocks:
            lines = [
                ln
                for ln in b.text.splitlines()
                if normalize_line(ln) not in noise_lines
            ]
            text = "\n".join(lines).strip()
            if text:
                kept.append(
                    Block(
                        text=text,
                        x0=b.x0,
                        y0=b.y0,
                        x1=b.x1,
                        y1=b.y1,
                        page=b.page,
                        page_w=b.page_w,
                        page_h=b.page_h,
                    )
                )
        result.append(kept)
    return result


def merge_broken_lines(text: str) -> str:
    """保守断行合并；代码样态块整块跳过。"""
    raw_lines = text.splitlines()
    if not raw_lines:
        return text
    # 按空行分块
    blocks: list[list[str]] = []
    cur: list[str] = []
    for ln in raw_lines:
        if not ln.strip():
            if cur:
                blocks.append(cur)
                cur = []
            continue
        cur.append(ln.rstrip())
    if cur:
        blocks.append(cur)

    out_lines: list[str] = []
    for block in blocks:
        joined = "\n".join(block)
        if _is_code_like(joined):
            out_lines.extend(block)
            out_lines.append("")
            continue
        merged: list[str] = []
        buf = block[0]
        for nxt in block[1:]:
            prev = buf.rstrip()
            nxt_s = nxt.lstrip()
            if (
                prev
                and prev[-1] not in _TERMINATORS
                and not _LIST_OR_HEADING.match(nxt_s)
            ):
                buf = prev + nxt_s
            else:
                merged.append(buf)
                buf = nxt
        merged.append(buf)
        out_lines.extend(merged)
        out_lines.append("")
    return "\n".join(out_lines).strip() + "\n"


def _pages_to_text(pages: list[list[Block]]) -> str:
    parts: list[str] = []
    for page_blocks in pages:
        # 阅读顺序：先上后下，再左后右
        ordered = sorted(page_blocks, key=lambda b: (b.y0, b.x0))
        for b in ordered:
            parts.append(b.text.strip())
        if page_blocks:
            parts.append("")
    return merge_broken_lines("\n".join(parts))


def apply_single_file_filters(
    pages: list[list[Block]],
    *,
    noise_patterns: Iterable[str] | None = None,
    cross_file_noise: set[str] | None = None,
) -> list[list[Block]]:
    pages = _filter_page_numbers(pages)
    pages = _filter_headers_footers(pages)
    pages = _filter_watermarks(pages)
    pages = _filter_quality(pages)
    pages = _filter_duplicate_lines(pages)
    pages = _filter_patterns(pages, _compile_patterns(noise_patterns))
    if cross_file_noise:
        pages = _filter_cross_file_noise(pages, cross_file_noise)
    return pages


def compute_cross_file_noise(
    per_file_head_tail: list[list[str]],
) -> set[str]:
    """头尾行出现在 >50% 文件中 → 推广/模板噪声。文件数 <3 时跳过。"""
    n = len(per_file_head_tail)
    if n < _CROSS_FILE_MIN_FILES:
        return set()
    counts: dict[str, int] = {}
    for lines in per_file_head_tail:
        for norm in set(lines):
            if len(norm) < _CROSS_FILE_MIN_LEN:
                continue
            counts[norm] = counts.get(norm, 0) + 1
    return {k for k, c in counts.items() if c / n > _CROSS_FILE_RATIO}


def extract_pdf(
    path: str | Path,
    *,
    ocr_enabled: bool = True,
    min_chars: int = 30,
    noise_patterns: Iterable[str] | None = None,
    cross_file_noise: set[str] | None = None,
    cache_path: Path | None = None,
    use_cache: bool = True,
    write_cache: bool = True,
) -> ExtractResult:
    """单文件提取。纯函数：不读项目配置。"""
    pdf_path = Path(path)
    t0 = time.perf_counter()
    stats = ExtractStats(path=str(pdf_path))

    if use_cache and cache_path and is_cache_fresh(pdf_path, cache_path):
        text = cache_path.read_text(encoding="utf-8")
        stats.chars = len(text)
        stats.from_cache = True
        stats.elapsed_sec = time.perf_counter() - t0
        return ExtractResult(text=text, stats=stats, head_tail_lines=[])

    pages, ocr_count = _extract_raw_pages(
        pdf_path, ocr_enabled=ocr_enabled, min_chars=min_chars
    )
    stats.pages = len(pages)
    stats.ocr_pages = ocr_count
    head_tail = _collect_head_tail_lines(pages)

    pages = apply_single_file_filters(
        pages,
        noise_patterns=noise_patterns,
        cross_file_noise=cross_file_noise,
    )
    text = _pages_to_text(pages)
    stats.chars = len(text)
    stats.elapsed_sec = time.perf_counter() - t0

    if write_cache and cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text, encoding="utf-8")

    return ExtractResult(text=text, stats=stats, head_tail_lines=head_tail)


def _worker_extract(payload: dict) -> dict:
    """进程池 worker：返回可 pickle 的字典。"""
    path = payload["path"]
    print(f"[PDF] 开始 {payload['rel']}", flush=True)
    result = extract_pdf(
        path,
        ocr_enabled=payload["ocr_enabled"],
        min_chars=payload["min_chars"],
        noise_patterns=payload["noise_patterns"],
        cache_path=None,
        use_cache=False,
        write_cache=False,
    )
    print(
        f"[PDF] 完成 {payload['rel']}: {result.stats.pages} 页 / "
        f"{result.stats.chars} 字 / OCR {result.stats.ocr_pages} / "
        f"{result.stats.elapsed_sec:.1f}s",
        flush=True,
    )
    return {
        "path": path,
        "rel": payload["rel"],
        "text": result.text,
        "head_tail": result.head_tail_lines,
        "stats": {
            "pages": result.stats.pages,
            "chars": result.stats.chars,
            "ocr_pages": result.stats.ocr_pages,
            "elapsed_sec": result.stats.elapsed_sec,
        },
    }


def extract_corpus(
    data_dir: str | Path,
    extracted_dir: str | Path,
    *,
    ocr_enabled: bool = True,
    min_chars: int = 30,
    noise_patterns: Iterable[str] | None = None,
    workers: int = 1,
) -> list[ExtractStats]:
    """两阶段合集提取：单文件规则 → 跨文件头尾频率 → 写最终缓存。"""
    data_dir = Path(data_dir)
    extracted_dir = Path(extracted_dir)
    # 小文件先跑，尽快看到进度；大图解书（易 OCR）放后面
    pdfs = sorted(
        (p for p in data_dir.rglob("*.pdf") if p.is_file()),
        key=lambda p: p.stat().st_size,
    )
    if not pdfs:
        logger.info(f"[PDF] 未找到 PDF：{data_dir}")
        return []

    payloads = []
    for pdf in pdfs:
        rel = str(pdf.relative_to(data_dir)).replace("\\", "/")
        payloads.append(
            {
                "path": str(pdf),
                "rel": rel,
                "ocr_enabled": ocr_enabled,
                "min_chars": min_chars,
                "noise_patterns": list(noise_patterns or []),
            }
        )

    mode = "OCR开" if ocr_enabled else "仅文本层(无OCR)"
    print(
        f"[PDF] 共 {len(payloads)} 个文件，workers={workers}，{mode}",
        flush=True,
    )

    interim: list[dict] = []
    if workers <= 1 or len(payloads) == 1:
        for p in payloads:
            interim.append(_worker_extract(p))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_worker_extract, p): p for p in payloads}
            done = 0
            for fut in as_completed(futs):
                interim.append(fut.result())
                done += 1
                print(f"[PDF] 进度 {done}/{len(payloads)} 文件", flush=True)

    # 保持与输入顺序一致，便于日志阅读
    by_path = {item["path"]: item for item in interim}
    ordered = [by_path[p["path"]] for p in payloads if p["path"] in by_path]

    noise = compute_cross_file_noise([item["head_tail"] for item in ordered])
    if noise:
        logger.info(f"[PDF] 跨文件噪声行 {len(noise)} 条（头尾频率）")

    stats_list: list[ExtractStats] = []
    for item in ordered:
        text = item["text"]
        if noise:
            lines = [
                ln
                for ln in text.splitlines()
                if normalize_line(ln) not in noise
            ]
            text = "\n".join(lines).strip() + ("\n" if lines else "")
            text = merge_broken_lines(text)

        pdf_path = Path(item["path"])
        out = cache_path_for(pdf_path, data_dir, extracted_dir)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")

        st = ExtractStats(
            path=item["path"],
            pages=item["stats"]["pages"],
            chars=len(text),
            ocr_pages=item["stats"]["ocr_pages"],
            elapsed_sec=item["stats"]["elapsed_sec"],
            from_cache=False,
        )
        stats_list.append(st)
        logger.info(
            f"[PDF] {item['rel']}: {st.pages} 页 / {st.chars} 字 / "
            f"OCR {st.ocr_pages} 页 / {st.elapsed_sec:.1f}s → {out}"
        )
    return stats_list


def extract_pdf_for_project(
    pdf_path: Path,
    *,
    data_dir: Path,
    storage_dir: Path,
    ocr_enabled: bool = True,
    min_chars: int = 30,
    noise_patterns: Iterable[str] | None = None,
) -> str:
    """项目集成入口：走 storage/extracted 缓存；未命中则单文件提取（无跨文件层）。"""
    extracted_dir = storage_dir / "extracted"
    cache = cache_path_for(pdf_path, data_dir, extracted_dir)
    result = extract_pdf(
        pdf_path,
        ocr_enabled=ocr_enabled,
        min_chars=min_chars,
        noise_patterns=noise_patterns,
        cache_path=cache,
        use_cache=True,
        write_cache=True,
    )
    if result.stats.from_cache:
        logger.info(f"[PDF] 缓存命中：{cache.name}")
    else:
        logger.info(
            f"[PDF] 已提取 {pdf_path.name}：{result.stats.pages} 页 / "
            f"{result.stats.chars} 字 / OCR {result.stats.ocr_pages} 页"
        )
    return result.text


def main(argv: list[str] | None = None) -> None:
    from LinxiAgent.core.config import PKG_DIR, load_config
    from LinxiAgent.core.log import setup_logging

    setup_logging()
    parser = argparse.ArgumentParser(
        description="预热 PDF 提取缓存（混合提取 + 统计过滤）。"
        "改规则后请删除 storage/extracted/ 再跑。"
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="按文件并行进程数"
    )
    parser.add_argument(
        "--no-ocr",
        action="store_true",
        help="关闭 OCR，只抽文本层（图解书会快很多，扫描页可能为空）",
    )
    parser.add_argument(
        "--data-dir", type=str, default=None, help="覆盖配置 DATA_DIR"
    )
    parser.add_argument(
        "--storage-dir", type=str, default=None, help="覆盖配置 STORAGE_DIR"
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    data_dir = Path(args.data_dir or cfg.get("DATA_DIR") or "data")
    storage_dir = Path(args.storage_dir or cfg.get("STORAGE_DIR") or "storage")
    if not data_dir.is_absolute():
        data_dir = PKG_DIR / data_dir
    if not storage_dir.is_absolute():
        storage_dir = PKG_DIR / storage_dir

    patterns = cfg.get("PDF_NOISE_PATTERNS") or []
    if isinstance(patterns, str):
        patterns = [patterns]

    ocr_enabled = str(cfg.get("PDF_OCR_ENABLED", "true")).lower() == "true"
    if args.no_ocr:
        ocr_enabled = False

    print(
        f"[PDF] 提取缓存 → {storage_dir / 'extracted'}\n"
        f"  规则变更后请删除该目录再跑。"
    )
    stats = extract_corpus(
        data_dir,
        storage_dir / "extracted",
        ocr_enabled=ocr_enabled,
        min_chars=int(cfg.get("PDF_OCR_MIN_CHARS", 30)),
        noise_patterns=list(patterns),
        workers=max(1, args.workers),
    )
    if not stats:
        print("[PDF] 无文件")
        return
    total_pages = sum(s.pages for s in stats)
    total_ocr = sum(s.ocr_pages for s in stats)
    total_chars = sum(s.chars for s in stats)
    total_sec = sum(s.elapsed_sec for s in stats)
    print(
        f"[PDF] 完成 {len(stats)} 个文件："
        f"{total_pages} 页 / {total_chars} 字 / OCR {total_ocr} 页 / "
        f"合计耗时 {total_sec:.1f}s"
    )


if __name__ == "__main__":
    main()
