# 文档加载与切块（参考 TinyRAG ReadFiles）
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, TypedDict

logger = logging.getLogger(__name__)

# PDF 切块后最短有效字符（仅 PDF）；md/txt 不受影响
_PDF_MIN_CHUNK_CHARS = 50
_PUNCT = set(".,;:!?。，、；：！？··—-_~`\"'（）()【】[]《》<>|\\/")


class Chunk(TypedDict):
    text: str
    source: str
    chunk_id: int


def _pdf_options() -> dict[str, Any]:
    """从项目配置注入 PDF 提取参数（pdf_extract 本身不读 .config）。"""
    from LinxiAgent.core.config import PKG_DIR, load_config

    cfg = load_config()

    def _resolve(value: str | None, default: str) -> Path:
        path = Path(value or default)
        return path if path.is_absolute() else PKG_DIR / path

    patterns = cfg.get("PDF_NOISE_PATTERNS") or []
    if isinstance(patterns, str):
        patterns = [patterns]

    return {
        "data_dir": _resolve(cfg.get("DATA_DIR"), "data"),
        "storage_dir": _resolve(cfg.get("STORAGE_DIR"), "storage"),
        "ocr_enabled": str(cfg.get("PDF_OCR_ENABLED", "true")).lower() == "true",
        "min_chars": int(cfg.get("PDF_OCR_MIN_CHARS", 30)),
        "noise_patterns": list(patterns),
    }


def _effective_chars(text: str) -> int:
    return sum(1 for c in text if not c.isspace() and c not in _PUNCT)


class ReadFiles:
    """递归读取目录下的 md / txt / pdf，并按长度切块。"""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self.file_list = self.get_files()

    # 收集支持的文件路径
    def get_files(self) -> list[Path]:
        if not self._path.exists():
            return []

        files: list[Path] = []
        for p in sorted(self._path.rglob("*")):
            if p.suffix.lower() in {".md", ".txt", ".pdf"} and p.is_file():
                files.append(p)
        return files

    # 读取全部文件并切块，返回带来源的 chunk 列表
    def get_chunks(
        self,
        max_token_len: int = 600,
        cover_content: int = 150,
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        for file in self.file_list:
            try:
                content = self.read_file_content(file)
            except Exception as e:
                logger.warning(f"[RAG] 跳过无法读取的文件 {file.name}: {e}")
                continue

            if not content.strip():
                logger.warning(f"[RAG] 跳过空文本（可能是扫描版 PDF）: {file.name}")
                continue

            # 相对 data 根目录的路径，便于展示来源
            try:
                rel = str(file.relative_to(self._path))
            except ValueError:
                rel = file.name

            is_pdf = file.suffix.lower() == ".pdf"
            parts = self.get_chunk(
                content,
                max_token_len=max_token_len,
                cover_content=cover_content,
            )
            for i, text in enumerate(parts):
                text = text.strip()
                if not text:
                    continue
                if is_pdf and _effective_chars(text) < _PDF_MIN_CHUNK_CHARS:
                    continue
                chunks.append(
                    {
                        "text": text,
                        "source": rel.replace("\\", "/"),
                        "chunk_id": i,
                    }
                )
        return chunks

    # 兼容旧接口：只返回文本
    def get_content(
        self,
        max_token_len: int = 600,
        cover_content: int = 150,
    ) -> list[str]:
        return [
            c["text"]
            for c in self.get_chunks(max_token_len, cover_content)
        ]

    # 按行粗切，再按字符长度组块（中文场景用字符近似 token）
    @classmethod
    def get_chunk(
        cls,
        text: str,
        max_token_len: int = 600,
        cover_content: int = 150,
    ) -> list[str]:
        chunk_text: list[str] = []
        curr_len = 0
        curr_chunk = ""
        token_len = max(max_token_len - cover_content, 1)

        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            line_len = len(line)

            if line_len > max_token_len:
                if curr_chunk:
                    chunk_text.append(curr_chunk)
                    curr_chunk = ""
                    curr_len = 0
                start = 0
                while start < line_len:
                    end = min(start + token_len, line_len)
                    piece = line[start:end]
                    chunk_text.append(curr_chunk[-cover_content:] + piece)
                    curr_chunk = piece
                    start = end
                curr_len = len(curr_chunk)
                continue

            if curr_len + line_len <= token_len:
                curr_chunk += line + "\n"
                curr_len += line_len + 1
            else:
                chunk_text.append(curr_chunk)
                overlap = curr_chunk[-cover_content:] if cover_content else ""
                curr_chunk = overlap + line + "\n"
                curr_len = len(curr_chunk)

        if curr_chunk.strip():
            chunk_text.append(curr_chunk)

        return chunk_text

    @classmethod
    def read_file_content(cls, file_path: str | Path) -> str:
        path = Path(file_path)
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return cls.read_pdf(path)
        if suffix == ".md":
            return cls.read_markdown(path)
        if suffix == ".txt":
            return cls.read_text(path)
        raise ValueError(f"不支持的文件类型：{path}")

    @classmethod
    def read_pdf(cls, file_path: Path) -> str:
        from LinxiAgent.rag.pdf_extract import extract_pdf_for_project

        opts = _pdf_options()
        return extract_pdf_for_project(
            Path(file_path),
            data_dir=opts["data_dir"],
            storage_dir=opts["storage_dir"],
            ocr_enabled=opts["ocr_enabled"],
            min_chars=opts["min_chars"],
            noise_patterns=opts["noise_patterns"],
        )

    @classmethod
    def read_markdown(cls, file_path: Path) -> str:
        raw = file_path.read_text(encoding="utf-8")
        text = re.sub(r"```.*?```", "", raw, flags=re.S)
        text = re.sub(r"`([^`]*)`", r"\1", text)
        text = re.sub(r"!\[.*?\]\(.*?\)", "", text)
        text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
        text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)
        text = re.sub(r"[*_~>|-]{1,}", " ", text)
        text = re.sub(r"http\S+", "", text)
        return text

    @classmethod
    def read_text(cls, file_path: Path) -> str:
        return file_path.read_text(encoding="utf-8")
