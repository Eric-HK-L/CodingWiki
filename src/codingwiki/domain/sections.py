"""页面章节切分（S39，优化架构 v1.1 §17.2）：纯字符串变换，无文件 I/O。

人工段保护的最小单位是「二级章节」：从一行 `## 标题` 到下一个二级标题之前。
章节原文逐字保留，只有章节之间的空行在重组时被规范化。
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# 内容标记（单行 HTML 注释，紧贴章节标题行之前；渲染不可见，§17.1）
STALE_MARKER = "<!-- codingwiki:stale-section -->"
UNMERGED_MARKER = "<!-- codingwiki:unmerged -->"
_MARKERS = frozenset({STALE_MARKER, UNMERGED_MARKER})

_HEADING = re.compile(r"^##(?!#)[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_INNER_WS = re.compile(r"[ \t]+")
_CLOSING_HASHES = re.compile(r"[ \t]+#+[ \t]*$")
_EVIDENCE_ID = re.compile(r"\[E\d+\]")
_FENCE_PREFIXES = ("```", "~~~")
LINE_ENDINGS = re.compile(r"\r\n?")


@dataclass(frozen=True)
class Section:
    """一个二级章节。title 为空串表示首个二级标题之前的「前言」。"""

    title: str
    text: str  # 标题行起到下一二级标题前；首尾空行已去掉，章节内部逐字保留
    marker: str = ""  # 紧贴标题行的系统标记（STALE_MARKER / UNMERGED_MARKER）

    @property
    def title_norm(self) -> str:
        return normalize_title(self.title)


def normalize_title(title: str) -> str:
    """规范化章节标题：去首尾空白、压缩内部空白、去 ATX 闭合 #（须前置空白，`C#` 不受影响）。

    不做大小写折叠、不做模糊匹配（优化架构 §7.2「精确匹配，不模糊」）。
    """
    text = _INNER_WS.sub(" ", title.strip())
    return _CLOSING_HASHES.sub("", text).strip()


def split_sections(body: str) -> list[Section]:
    """把正文切成章节序列（首个元素是前言，可能为空）。"""
    body = LINE_ENDINGS.sub("\n", body)
    sections: list[Section] = []
    title = ""
    marker = ""
    lines: list[str] = []
    in_fence = False
    for line in body.split("\n"):
        stripped = line.lstrip(" ")
        if stripped[:3] in _FENCE_PREFIXES:
            in_fence = not in_fence
            lines.append(line)
            continue
        match = None if in_fence else _HEADING.match(line)
        if match is None:
            lines.append(line)
            continue
        # 紧贴新标题之前的标记行属于新章节；标题行是章节原文的第一行
        trailing, carried = _pop_marker(lines)
        sections.append(Section(title=title, text=_text(trailing), marker=marker))
        title, marker, lines = match.group(1), carried, [line]
    sections.append(Section(title=title, text=_text(lines), marker=marker))
    return sections


def join_sections(sections: Iterable[Section]) -> str:
    """重组正文：章节之间空一行；空前言不输出。返回值以换行结尾。"""
    parts: list[str] = []
    for section in sections:
        if not section.title and not section.text.strip():
            continue
        block = section.text if section.text else f"## {section.title}"
        parts.append(f"{section.marker}\n{block}" if section.marker else block)
    return "\n\n".join(parts) + ("\n" if parts else "")


def find_section(sections: Sequence[Section], title: str) -> Section | None:
    """按规范化标题精确匹配（不模糊）；重复标题取第一个。"""
    wanted = normalize_title(title)
    return next(
        (section for section in sections if section.title and section.title_norm == wanted), None
    )


def human_hash(texts: Iterable[str]) -> str:
    """人工段规范化哈希：逐行去尾空白、CRLF 归一、证据编号 `[E\\d+]` 掩码为 `[E]`。"""
    blocks = [
        "\n".join(line.rstrip() for line in LINE_ENDINGS.sub("\n", text).strip("\n").split("\n"))
        for text in texts
        if text.strip()
    ]
    masked = _EVIDENCE_ID.sub("[E]", "\n\n".join(blocks))
    return hashlib.sha256(masked.encode("utf-8")).hexdigest()


def text_hash(text: str) -> str:
    """比较用的规范化文本哈希（不掩码证据编号）：导出章节是否被改动。"""
    lines = [line.rstrip() for line in LINE_ENDINGS.sub("\n", text).strip("\n").split("\n")]
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def is_marker_line(line: str) -> bool:
    return line.strip() in _MARKERS


def _pop_marker(lines: list[str]) -> tuple[list[str], str]:
    """去掉尾部最后一个非空行里的系统标记，返回 (剩余行, 标记)。"""
    marker = ""
    for index in range(len(lines) - 1, -1, -1):
        if not lines[index].strip():
            continue
        if lines[index].strip() in _MARKERS:
            marker = lines[index].strip()
            del lines[index]
        break
    return lines, marker


def _text(lines: list[str]) -> str:
    return "\n".join(lines).strip("\n")


__all__ = [
    "STALE_MARKER",
    "UNMERGED_MARKER",
    "Section",
    "find_section",
    "human_hash",
    "is_marker_line",
    "join_sections",
    "normalize_title",
    "split_sections",
    "text_hash",
]
