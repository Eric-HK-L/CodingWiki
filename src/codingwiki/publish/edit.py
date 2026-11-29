"""人工编辑落盘（S39，优化架构 v1.1 §17.9）：`wiki edit` / `wiki sync-back` 的用例层。

人工章节只能经这里写入草稿区。受保护页一律重新校验后入草稿区，校验不过不写盘
（抛输入错误，退出码 2）。纯文本变换在 `merge.PageMerger`，这里只负责取数、校验、落盘。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from codingwiki.domain.sections import split_sections, text_hash
from codingwiki.domain.wiki import Page, PageDeps, TaskMeta, VerifyReport
from codingwiki.errors import InputError
from codingwiki.generate.incremental import evidence_refs
from codingwiki.publish.merge import (
    SYSTEM_EXPORT_SECTIONS,
    PageMerger,
    SyncReport,
    dump_page,
    load_page,
)
from codingwiki.publish.repo_wiki import wiki_page_name
from codingwiki.publish.store import FilesystemPageStore

if TYPE_CHECKING:
    from codingwiki.verify import PageVerifier

_EVIDENCE_REF = re.compile(r"\[(E\d+)\]")

MODE_SUPPLEMENT = "supplement"
MODE_REWRITE = "rewrite"


@dataclass(frozen=True)
class EditResult:
    """`wiki edit` 的结果。"""

    page_id: str
    mode: str
    human_sections: list[str]
    report: VerifyReport


@dataclass(frozen=True)
class SyncBackResult:
    """单个页面的 sync-back 结果（未变化的页不出现）。"""

    page_id: str
    version: str
    report: VerifyReport | None  # None = 只报告、未写盘（页面没有被改动的章节）
    sync: SyncReport


def apply_edit(
    store: FilesystemPageStore,
    verifier: PageVerifier,
    page_id: str,
    *,
    mode: str,
    body_md: str,
    section: str = "",
) -> EditResult:
    """supplement：写入 / 替换一个二级章节；rewrite：整页人工接管。"""
    loaded = store.load_draft(page_id)
    meta = store.draft_meta(page_id)
    if loaded is None or meta is None:
        raise InputError(
            f"草稿区没有页面 {page_id}，无法 wiki edit；请先执行 wiki generate 生成该页"
        )
    page = load_page(*loaded)
    if mode == MODE_SUPPLEMENT:
        _check_refs(page_id, body_md, page)
        page = PageMerger().supplement(page, section, body_md)
    elif mode == MODE_REWRITE:
        page = PageMerger().rewrite(page, body_md)
    else:
        raise InputError(f"未知的 --mode: {mode}")
    protection = page.meta.protection
    page_text, result_text = dump_page(page)
    report = verifier.verify(page_text, result_text, meta)
    if report.status != "passed":
        raise InputError(
            f"页面 {page_id} 编辑后校验未通过，未写盘："
            + "; ".join(f"[{i.rule}] {i.message}" for i in report.issues if i.severity == "error")
        )
    _stage(store, page_id, page_text, result_text, report, meta)
    return EditResult(
        page_id=page_id,
        mode=mode,
        human_sections=list(protection.human_sections) if protection else [],
        report=report,
    )


def apply_sync_back(
    store: FilesystemPageStore,
    verifier_factory: Callable[[set[str]], PageVerifier],
    from_dir: Path,
    *,
    version: str = "",
) -> list[SyncBackResult]:
    """把导出目录里的外部改动吸收为人工章节。

    基线取 `version`；缺省时在全部历史版本的导出中选「差异章节数最少」的版本
    （并列取最新），避免把机器侧后续改动误吸为人工内容。
    """
    if not from_dir.is_dir():
        raise InputError(f"sync-back 来源目录不存在: {from_dir}")
    versions = [version] if version else store.list_versions()
    if not versions:
        raise InputError("仓库还没有发布版本，无法 sync-back；请先执行 wiki publish")
    exports = {item: _export_baseline(store, from_dir, item) for item in versions}
    if not version:
        versions.sort(key=lambda item: (_diff_count(exports[item][1]), item))
    chosen = versions[0]
    names, rows = exports[chosen]

    page_ids = set(store.list_drafts())
    results: list[SyncBackResult] = []
    for page_id, external, baseline in rows:
        if page_id == "home" or page_id not in page_ids:
            continue  # home 页由系统生成，不吸收
        loaded = store.load_draft(page_id)
        meta = store.draft_meta(page_id)
        if loaded is None or meta is None:
            continue
        page = load_page(*loaded)
        sync = PageMerger().sync_back(page, external, baseline_md=baseline, link_names=names)
        if not sync.changed:
            results.append(SyncBackResult(page_id, chosen, None, sync))
            continue
        page_text, result_text = dump_page(sync.page)
        report = verifier_factory(page_ids).verify(page_text, result_text, meta)
        if report.status == "passed":
            _stage(store, page_id, page_text, result_text, report, meta)
        results.append(SyncBackResult(page_id, chosen, report, sync))
    return results


# ---------------------------------------------------------------- 内部


def _check_refs(page_id: str, section_md: str, page: Page) -> None:
    """人工章节里的 [E] 引用必须存在于页面当前证据中（逐条列出缺失项）。"""
    known = {item.id for item in page.result.evidence} if page.result is not None else set()
    missing = sorted({ref for ref in _EVIDENCE_REF.findall(section_md) if ref not in known})
    if missing:
        raise InputError(
            f"页面 {page_id} 的人工章节引用了页面证据中不存在的编号: {', '.join(missing)}；"
            "可用编号见该页「出处」段"
        )


def _stage(
    store: FilesystemPageStore,
    page_id: str,
    page_text: str,
    result_text: str,
    report: VerifyReport,
    meta: TaskMeta,
) -> None:
    """写草稿区；依赖记录沿用，只刷新正文实际引用的证据定位。"""
    deps = store.load_deps().get(page_id) or PageDeps(
        page_id=page_id,
        snapshot_id=meta.snapshot_id,
        files={},
        symbols=[],
        evidence_ids=[item.id for item in meta.evidence],
        prompt_version=meta.prompt_version,
    )
    deps = deps.model_copy(update={"evidence_refs": evidence_refs(page_text, meta)})
    store.stage(page_text, result_text, report, meta, deps=deps)


def _export_baseline(
    store: FilesystemPageStore, from_dir: Path, version: str
) -> tuple[dict[str, str], list[tuple[str, str, str]]]:
    """某版本导出：(导出文件名 → page_id, [(page_id, 外部文件内容, 该版本导出原文)])。"""
    index = store.version_index(version)
    if index is None:
        raise InputError(f"发布版本不存在: {version}")
    wiki_dir = store.version_dir(version) / "wiki"
    names = {wiki_page_name(entry.page_id): entry.page_id for entry in index.pages}
    rows: list[tuple[str, str, str]] = []
    for entry in index.pages:
        name = wiki_page_name(entry.page_id)
        external = from_dir / f"{name}.md"
        if not external.is_file():
            continue
        baseline_file = wiki_dir / f"{name}.md"
        baseline = baseline_file.read_text(encoding="utf-8") if baseline_file.is_file() else ""
        rows.append((entry.page_id, external.read_text(encoding="utf-8"), baseline))
    return names, rows


def _diff_count(rows: list[tuple[str, str, str]]) -> int:
    """外部文件相对基线有差异的章节数（粗筛，不落盘）。"""
    total = 0
    for _page_id, external, baseline in rows:
        base = {s.title_norm: s.text for s in split_sections(baseline)} if baseline else {}
        for section in split_sections(external):
            if not section.title or section.title_norm in SYSTEM_EXPORT_SECTIONS:
                continue
            old = base.get(section.title_norm)
            if old is None or text_hash(old) != text_hash(section.text):
                total += 1
    return total


__all__ = [
    "MODE_REWRITE",
    "MODE_SUPPLEMENT",
    "EditResult",
    "SyncBackResult",
    "apply_edit",
    "apply_sync_back",
]
