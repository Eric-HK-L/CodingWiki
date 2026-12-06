"""查询理解（S42，架构 §4.3 / §21）。

L1 符号直达：查询中的标识符命中快照符号/事实名目录，直接产生候选块；
L2 术语改写：标识符拆词变体 + 可选别名表，确定性、无模型调用；
L3 多查询扩展：由检索层在 `--expand` 时用首轮伪相关反馈补齐（见 search.py）。

本模块不做 I/O、不打日志：目录由索引块构建，绑定当前索引快照。
符号/事实名包括代码符号、配置键、构建目标与测试名（来自块上下文头）。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from codingwiki.domain.rag import Chunk, QueryPlan
from codingwiki.retrieval.tokenize import identifiers

_MAX_DIRECT_SYMBOLS = 8
_MAX_REWRITES = 3
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
# 定位线索：单英文词 + 这些词时，才把文件名（而不是仅符号名）当直达候选
_LOCATION_CUE = re.compile(r"在哪|哪里|实现|定义|文件|代码")


class SymbolSource(Protocol):
    """名称目录协议：命中时返回归一化词元（小写）。"""

    def find_symbols(self, name: str, limit: int = _MAX_DIRECT_SYMBOLS) -> list[str]: ...


class SymbolDirectory:
    """从索引块构建的符号/事实名目录（查询期零 I/O，与索引快照一致）。

    名字来源：代码块 `symbol`（含限定名末段）与非 Wiki 块的上下文头中的
    标识符词元（配置键、构建目标、测试名）。wiki 块不参与，
    避免把“符号直达”混成页面命中。文件名单独成表，仅在“单英文词 + 定位线索”
    时参与 L1（`bfc 的实现在哪`），防止 `issue` 这类英文普通词误触发。
    """

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._names: set[str] = set()
        self._files: set[str] = set()
        for chunk in chunks:
            if chunk.trust_tier == "wiki":
                continue
            self._names |= _chunk_names(chunk)
            self._files |= _file_names(chunk)

    def find_symbols(self, name: str, limit: int = _MAX_DIRECT_SYMBOLS) -> list[str]:
        key = name.strip().lower()
        if not key or limit <= 0 or key not in self._names:
            return []
        return [key]

    def find_file(self, name: str, limit: int = _MAX_DIRECT_SYMBOLS) -> list[str]:
        key = name.strip().lower()
        if not key or limit <= 0 or key not in self._files:
            return []
        return [key]


def build_direct_map(chunks: Sequence[Chunk]) -> dict[str, list[int]]:
    """名称词元 → 块下标（与 SymbolDirectory 同口径，供检索层直达候选）。"""
    mapping: dict[str, list[int]] = {}
    for index, chunk in enumerate(chunks):
        if chunk.trust_tier == "wiki":
            continue
        for name in _chunk_names(chunk):
            mapping.setdefault(name, []).append(index)
    return mapping


class QueryUnderstanding:
    """确定性的查询理解：L1 符号直达 + L2 术语改写。"""

    def __init__(self, symbols: SymbolSource) -> None:
        self._symbols = symbols

    def analyze(
        self,
        query: str,
        facts_index: object | None = None,
        terms: Sequence[str] | None = None,
    ) -> QueryPlan:
        """返回 QueryPlan；facts_index 显式提供时优先用其符号反查。"""
        original = query.strip()
        if not original:
            return QueryPlan(original="")

        tokens = _candidate_tokens(original)
        source = facts_index if facts_index is not None else self._symbols
        direct = _direct_symbols(tokens, source)
        file_names: list[str] = []
        if facts_index is None:
            file_hit = _sole_file_token(original, source)
            if file_hit:
                file_names.append(file_hit)
        rewritten = _rewrites(original, tokens, terms)
        return QueryPlan(
            original=original,
            rewritten=rewritten,
            direct_symbols=direct,
            file_names=file_names,
            expanded=False,
        )


def _candidate_tokens(query: str) -> list[str]:
    """候选标识符：下划线/驼峰词 + 全大写缩写/含数字词，去重后按长度降序。

    中文问句里若只有**一个** ASCII 普通词（如 `rng 模块在哪`），把它也当作
    标识符候选：单个英文词嵌在中文里通常是符号名；`issue` 这类多词英文句子
    不参与，避免普通英文词误触发符号直达。
    """
    tokens = set(identifiers(query))
    words = [match.group(0) for match in _WORD.finditer(query)]
    for word in words:
        if len(word) >= 3 and (word.isupper() or any(ch.isdigit() for ch in word)):
            tokens.add(word)
    if len(words) == 1 and words[0].islower() and len(words[0]) >= 3:
        tokens.add(words[0])
    return sorted(tokens, key=lambda word: (-len(word), word.lower()))


def _direct_symbols(tokens: Sequence[str], source: SymbolSource | object) -> list[str]:
    found: list[str] = []
    for token in tokens:
        if _lookup(source, token) and token.lower() not in found:
            found.append(token.lower())
            if len(found) >= _MAX_DIRECT_SYMBOLS:
                break
    return found


def _lookup(source: SymbolSource | object, token: str) -> bool:
    finder = getattr(source, "find_symbols", None)
    if finder is None:
        return False
    return bool(finder(token, _MAX_DIRECT_SYMBOLS))


def _sole_file_token(query: str, source: SymbolSource | object) -> str | None:
    """单英文词 + 定位线索时，允许按文件名直达（`bfc 的实现在哪`）。"""
    words = [match.group(0) for match in _WORD.finditer(query)]
    if len(words) != 1 or not words[0].islower() or len(words[0]) < 3:
        return None
    if not _LOCATION_CUE.search(query):
        return None
    finder = getattr(source, "find_file", None)
    if finder is None or not finder(words[0], _MAX_DIRECT_SYMBOLS):
        return None
    return words[0].lower()


def _rewrites(original: str, tokens: Sequence[str], terms: Sequence[str] | None) -> list[str]:
    """L2 附加查询：标识符拆词变体 + 别名展开；不含 original，去重且有上限。"""
    rewrites: list[str] = []
    lowered = original.lower()
    for token in tokens:
        parts = _split_identifier(token)
        if len(parts) < 2:
            continue
        variant = original.replace(token, " ".join(parts), 1)
        _append(variant, rewrites, original)
    for alias, expansion in _term_pairs(terms):
        if alias in lowered:
            _append(f"{original} {expansion}", rewrites, original)
        if len(rewrites) >= _MAX_REWRITES:
            break
    return rewrites


def _append(candidate: str, rewrites: list[str], original: str) -> None:
    candidate = candidate.strip()
    if (
        candidate
        and candidate != original
        and candidate not in rewrites
        and len(rewrites) < _MAX_REWRITES
    ):
        rewrites.append(candidate)


def _term_pairs(terms: Sequence[str] | None) -> list[tuple[str, str]]:
    """`"别名=展开"` 形式的别名表；无等号/空项的条目忽略。"""
    pairs: list[tuple[str, str]] = []
    for entry in terms or ():
        alias, sep, expansion = entry.partition("=")
        alias = alias.strip().lower()
        expansion = expansion.strip()
        if sep and alias and expansion:
            pairs.append((alias, expansion))
    return pairs


def _split_identifier(word: str) -> list[str]:
    return [part for part in _CAMEL.sub("_", word).replace("-", "_").split("_") if part]


def _chunk_names(chunk: Chunk) -> set[str]:
    names: set[str] = set()
    if chunk.symbol:
        normalized = chunk.symbol.replace(".", "::")
        names.add(chunk.symbol.lower())
        names.add(normalized.rsplit("::", 1)[-1].lower())
    # 配置键/构建目标/测试名来自上下文头；代码块只认符号名，避免文件名词元
    # （如 PDCCH 出现在大量路径里）把直达通道变成噪声。
    if chunk.source_type in {"config", "build", "test"}:
        names |= identifier_tokens(chunk.context_header)
    return {name for name in names if name}


def _file_names(chunk: Chunk) -> set[str]:
    """文件名（不含扩展名与目录）中的普通词元，供“单英文词 + 定位线索”使用。"""
    if chunk.trust_tier == "wiki" or not chunk.file:
        return set()
    stem = chunk.file.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    names = {part.lower() for part in _CAMEL.sub("_", stem).replace("-", "_").split("_")}
    return {name for name in names if len(name) >= 3 and name.isalpha()}


def identifier_tokens(text: str) -> set[str]:
    """上下文头中的标识符词元（小写）：下划线/驼峰/含数字。

    不收录裸全大写词（`CUDA`、`RAN` 这类领域缩写会在配置/构建路径里大量出现，
    容易把无关问题误判为符号直达）；`AERIAL_LOG_PATH` 等键靠下划线保留。
    """
    found: set[str] = set()
    for match in _WORD.finditer(text):
        word = match.group(0)
        if "_" in word or _CAMEL.search(word) or any(ch.isdigit() for ch in word):
            found.add(word.lower())
    return found


__all__ = [
    "QueryUnderstanding",
    "SymbolDirectory",
    "SymbolSource",
    "build_direct_map",
    "identifier_tokens",
]
