"""变更分级与证据重绑定（S39，优化架构 v1.1 §17.4 / §17.5）。全部确定性，不调用模型。

- grade_change：页面临界文件集 Δ 内的符号签名变化类型 → low / medium / high；
- EvidenceRebinder：旧页证据（file / symbol / quote）→ 新快照证据的编号映射；
- evidence_refs：页面正文实际引用的证据定位，写入 PageDeps 供分级与复算。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from codingwiki.domain.facts import RepoFacts, SymbolFact
from codingwiki.domain.wiki import Evidence, PageDeps, TaskMeta
from codingwiki.generate.modules import is_public_symbol

_SNIPPET_LINES = 40  # 与 package._SYMBOL_SNIPPET_LINES 同源：符号证据的片段行数
_WS = re.compile(r"\s+")
_EVIDENCE_REF = re.compile(r"\[(E\d+)\]")

GRADE_HIGH = "high"
GRADE_MEDIUM = "medium"
GRADE_LOW = "low"


def changed_files(deps: PageDeps, facts: RepoFacts) -> list[str]:
    """deps.files 中 blob 已变或已删除的文件（一级判定命中的 Δ）。"""
    blobs = facts.blob_by_path
    return sorted(path for path, sha in deps.files.items() if blobs.get(path) != sha)


def cited_symbols(deps: PageDeps) -> set[tuple[str, str]]:
    """页面正文引用的符号：{(文件路径, 符号名)}，来自 evidence_refs。"""
    pairs: set[tuple[str, str]] = set()
    for ref in deps.evidence_refs:
        location, sep, symbol = ref.rpartition("::")
        if sep and symbol:
            pairs.add((location.rsplit(":", 1)[0], symbol))
    return pairs


def evidence_refs(page_text: str, meta: TaskMeta) -> list[str]:
    """正文引用的 E 编号 → "path:line" 或 "path:line::symbol"（按编号升序）。"""
    by_id = {item.id: item for item in meta.evidence}
    refs: list[str] = []
    for evidence_id in sorted(set(_EVIDENCE_REF.findall(page_text)), key=_number):
        item = by_id.get(evidence_id)
        if item is None:
            continue  # 引用了任务包外的编号：由校验器报错，这里不登记
        location = f"{item.file}:{item.line_hint}"
        refs.append(f"{location}::{item.symbol}" if item.symbol else location)
    return refs


def grade_change(
    deps: PageDeps,
    delta: Sequence[str],
    old_facts: RepoFacts | None,
    new_facts: RepoFacts,
) -> str:
    """变更分级（§17.5）。只看签名与声明位置，不看函数体，不由模型判断。

    high   ← 公开符号或页面引用符号被删除、签名变化
    medium ← 无 high，且有公开 / 引用符号新增或声明行区间变化
    low    ← 其余
    旧快照事实不可得 → high（无法证明低风险时按最重处理）。
    """
    if old_facts is None:
        return GRADE_HIGH
    cited = cited_symbols(deps)
    grade = GRADE_LOW
    for path in delta:
        old_symbols = _symbols_by_name(old_facts, path)
        new_symbols = _symbols_by_name(new_facts, path)
        for name, old in old_symbols.items():
            if not _relevant(old, path, cited):
                continue
            new = new_symbols.get(name)
            if new is None or new.signature != old.signature:
                return GRADE_HIGH
            if (new.line, new.end_line) != (old.line, old.end_line):
                grade = GRADE_MEDIUM
        for name, new in new_symbols.items():
            if name not in old_symbols and _relevant(new, path, cited):
                grade = GRADE_MEDIUM
    return grade


def facts_loader(repo_id: str, base_dir: str | None = None) -> Callable[[str], RepoFacts | None]:
    """旧快照事实加载器：revision → RepoFacts。

    文件缺失或损坏返回 None；同一 revision 只读一次。
    """
    from codingwiki.facts import FilesystemFactStore

    store = FilesystemFactStore(base_dir)
    cache: dict[str, RepoFacts | None] = {}

    def load(revision: str) -> RepoFacts | None:
        if revision not in cache:
            try:
                cache[revision] = store.load(repo_id, revision)
            except ValueError:
                cache[revision] = None
        return cache[revision]

    return load


@dataclass(frozen=True)
class RebindResult:
    """证据重绑定结果。"""

    meta: TaskMeta  # 追加新证据后的任务元数据
    evidence: dict[str, Evidence]  # 新编号 → 证据（含追加项）
    mapping: dict[str, str | None]  # 旧编号 → 新编号；None = 失效
    changed: frozenset[str]  # 旧编号：片段内容已变化（§17.4 第 4 类）


class EvidenceRebinder:
    """旧页证据 → 新快照证据（§17.4）。read_text 返回工作树内文件全文，不可读返回 None。"""

    def __init__(self, facts: RepoFacts, read_text: Callable[[str], str | None]) -> None:
        self._facts = facts
        self._read_text = read_text
        self._symbols: dict[tuple[str, str], SymbolFact] | None = None

    def rebind(self, old_items: Sequence[Evidence], meta: TaskMeta) -> RebindResult:
        items = list(meta.evidence)
        by_id = {item.id: item for item in items}
        mapping: dict[str, str | None] = {}
        changed: set[str] = set()
        texts: dict[str, str | None] = {}
        for old in old_items:
            if old.id in mapping:
                continue
            found = _match(old, by_id.values())
            if found is not None:
                mapping[old.id] = found
                continue
            text = self._load(old.file, texts)
            if text is not None:
                located = _locate(text, old.quote)
                if located is not None:
                    mapping[old.id] = self._append(items, by_id, old, old.quote, located)
                    continue
                if old.symbol:
                    symbol = self._symbol(old.file, old.symbol)
                    if symbol is not None:
                        snippet = _lines(text, symbol.line, _SNIPPET_LINES)
                        if snippet.strip():
                            mapping[old.id] = self._append(items, by_id, old, snippet, symbol.line)
                            changed.add(old.id)
                            continue
            mapping[old.id] = None
        return RebindResult(
            meta=meta.model_copy(update={"evidence": items}),
            evidence=by_id,
            mapping=mapping,
            changed=frozenset(changed),
        )

    def _load(self, path: str, cache: dict[str, str | None]) -> str | None:
        if path not in cache:
            cache[path] = self._read_text(path)
        return cache[path]

    def _symbol(self, path: str, name: str) -> SymbolFact | None:
        if self._symbols is None:
            index: dict[tuple[str, str], SymbolFact] = {}
            for file in self._facts.files:
                for symbol in file.symbols:
                    index.setdefault((file.path, symbol.name), symbol)
            self._symbols = index
        return self._symbols.get((path, name))

    @staticmethod
    def _append(
        items: list[Evidence],
        by_id: dict[str, Evidence],
        old: Evidence,
        quote: str,
        line: int,
    ) -> str:
        new = Evidence(
            id=f"E{len(items) + 1}",
            file=old.file,
            symbol=old.symbol,
            quote=quote,
            line_hint=line,
        )
        items.append(new)
        by_id[new.id] = new
        return new.id


# ---------------------------------------------------------------- 内部


def _number(evidence_id: str) -> int:
    return int(evidence_id[1:])


def _normalize(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _match(old: Evidence, candidates: Iterable[Evidence]) -> str | None:
    """§17.4 第 1、2 类：同文件同符号同片段优先，其次同文件同片段。"""
    quote = _normalize(old.quote)
    same_quote = [
        item for item in candidates if item.file == old.file and _normalize(item.quote) == quote
    ]
    for item in same_quote:
        if item.symbol == old.symbol:
            return item.id
    return same_quote[0].id if same_quote else None


def _locate(text: str, quote: str) -> int | None:
    """片段仍在文件中：返回起始行号（1-based）；找不到返回 None。"""
    lines = text.split("\n")
    wanted = [_normalize(line) for line in quote.strip("\n").split("\n")]
    size = len(wanted)
    first = wanted[0]
    for index in range(len(lines) - size + 1):
        if _normalize(lines[index]) == first and all(
            _normalize(lines[index + offset]) == wanted[offset] for offset in range(1, size)
        ):
            return index + 1
    return None


def _lines(text: str, line: int, count: int) -> str:
    rows = text.split("\n")
    return "\n".join(rows[line - 1 : line - 1 + count])


def _symbols_by_name(facts: RepoFacts, path: str) -> dict[str, SymbolFact]:
    """文件内符号：qualified_name → 符号（同路径多条 FileFacts 时取先出现者）。"""
    symbols: dict[str, SymbolFact] = {}
    for file in facts.files:
        if file.path != path:
            continue
        for symbol in file.symbols:
            symbols.setdefault(symbol.qualified_name, symbol)
    return symbols


def _relevant(symbol: SymbolFact, path: str, cited: set[tuple[str, str]]) -> bool:
    return is_public_symbol(symbol) or (path, symbol.name) in cited


__all__ = [
    "GRADE_HIGH",
    "GRADE_LOW",
    "GRADE_MEDIUM",
    "EvidenceRebinder",
    "RebindResult",
    "changed_files",
    "cited_symbols",
    "evidence_refs",
    "facts_loader",
    "grade_change",
]
