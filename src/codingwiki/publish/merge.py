"""人工干预保护：三向合并、快照刷新与回同步（S39，优化架构 v1.1 §17.3 / §17.6 / §17.7 / §17.9）。

本模块只做文本变换与页面对象组装：不读写文件、不调用模型、不做校验；
文件读写由 CLI 负责，校验由 PageVerifier 负责，证据重绑定由 generate/incremental 负责。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from codingwiki.domain.front_matter import dump_front_matter, parse_front_matter
from codingwiki.domain.sections import (
    STALE_MARKER,
    UNMERGED_MARKER,
    Section,
    human_hash,
    is_marker_line,
    join_sections,
    normalize_title,
    split_sections,
    text_hash,
)
from codingwiki.domain.wiki import Evidence, Page, PageProtection, PageResult
from codingwiki.errors import InputError

SOURCES_TITLE = "出处"
# Repo Wiki 导出时由系统追加的章节（repo_wiki._render_page）：回同步时不吸收
SYSTEM_EXPORT_SECTIONS = frozenset({"参考源码", "模块依赖图", "调用关系", "调用链", "相关页面"})

_EVIDENCE_ID = re.compile(r"\[(E\d+)\]")
_LINK = re.compile(r"\]\(([^)\s]+)\)")
_SOURCE_LINE = re.compile(r"^\[(E\d+)\]:")
_USER_HEADING = re.compile(r"^##(?!#)[ \t]+(.*?)[ \t]*$")
_SOURCES_NORM = normalize_title(SOURCES_TITLE)

# 旧证据编号 → 新编号；None 表示该证据在新快照中已失效
RebindMap = Mapping[str, str | None]


@dataclass(frozen=True)
class SyncReport:
    """sync-back 的单页结果：吸收了哪些人工章节、忽略了什么。"""

    page: Page
    absorbed: list[str]  # 被吸收为人工章节的标题
    ignored: list[str]  # 系统章节，不吸收
    deleted: list[str]  # 外部被删除的章节：不回流（宁多勿丢），如实在此报告
    preamble_changed: bool  # 导出页前言被改动：无法按章节回流，如实报告

    @property
    def changed(self) -> bool:
        return bool(self.absorbed)


def load_page(page_text: str, result_text: str) -> Page:
    """草稿文本 → Page。result.json 不符合契约时报输入错误。"""
    meta, body = parse_front_matter(page_text)
    result: PageResult | None = None
    if result_text.strip():
        try:
            result = PageResult.model_validate_json(result_text)
        except ValueError as exc:
            raise InputError(f"result.json 不符合契约: {exc}") from exc
    return Page(meta=meta, body=body, result=result)


def dump_page(page: Page) -> tuple[str, str]:
    """Page → (page.md 文本, result.json 文本)。"""
    text = f"{dump_front_matter(page.meta)}\n{page.body}"
    if not text.endswith("\n"):
        text += "\n"
    return text, page.result.model_dump_json(indent=2) if page.result is not None else "{}"


def refresh_snapshot(
    page_text: str, result_text: str, old_snapshot: str, new_snapshot: str
) -> tuple[str, str]:
    """复用页的快照刷新（§17.6）：正文逐字节不变，只前移元信息。

    改动范围：front matter 的 snapshot、「## 出处」段内的快照号、result.json 的 snapshot。
    """
    meta, body = parse_front_matter(page_text)
    head = dump_front_matter(meta.model_copy(update={"snapshot": new_snapshot}))
    cut = body.find("\n## 出处")
    cut = cut if cut >= 0 else len(body)
    new_body = body[:cut] + body[cut:].replace(old_snapshot, new_snapshot)
    result = PageResult.model_validate_json(result_text)
    new_result = result.model_copy(update={"snapshot": new_snapshot})
    return f"{head}\n{new_body}", new_result.model_dump_json(indent=2)


class PageMerger:
    """三向合并与人工编辑的纯文本实现。"""

    def merge(
        self,
        old_page: Page,
        new_draft: Page,
        *,
        rebind: RebindMap | None = None,
        evidence: Mapping[str, Evidence] | None = None,
        full: bool = False,
        affected: Callable[[str], bool] | None = None,
    ) -> Page:
        """旧页 + 新模型草稿 → 合并页（§17.3）。

        full=True（high 分级）：机器章节全部取新草稿，人工章节插回原相邻位置；
        full=False（medium 分级）：未受影响的机器章节保留旧文，受影响的取新草稿，
        新草稿新增的章节不携带（最小影响）。
        """
        protection = old_page.meta.protection
        if protection is None or protection.mode == "generated":
            human: dict[str, str] = {}
        elif protection.mode == "rewritten":
            raise InputError("rewritten 页由 rewrite_refresh 处理，不参与三向合并")
        else:
            human = {normalize_title(title): title for title in protection.human_sections}
        if new_draft.result is None:
            raise InputError(f"页面 {new_draft.meta.id} 的新草稿缺少 result.json，无法合并")

        mapping: dict[str, str | None] = dict(rebind or {})
        old_secs = split_sections(old_page.body)
        new_secs = split_sections(new_draft.body)

        def is_human(section: Section) -> bool:
            return bool(section.title) and section.title_norm in human

        if full:
            out = _full_order(old_secs, new_secs, is_human, mapping)
        else:
            out = _partial_order(
                old_secs,
                new_secs,
                is_human,
                mapping,
                affected or (lambda _title: False),
            )
        body = join_sections(out)

        # 人工章节引用的证据并入 result，保证出处闭合
        result = new_draft.result
        known = {item.id for item in result.evidence}
        items = dict(evidence or {})
        extra = [
            items[evidence_id]
            for evidence_id in sorted(set(_EVIDENCE_ID.findall(body)))
            if evidence_id not in known and evidence_id in items
        ]
        if extra:
            result = result.model_copy(update={"evidence": list(result.evidence) + extra})
        reviewed = old_page.meta.reviewed_by or new_draft.meta.reviewed_by
        meta = new_draft.meta.model_copy(update={"protection": protection, "reviewed_by": reviewed})
        return Page(meta=meta, body=body, result=result)

    def rewrite_refresh(
        self,
        page: Page,
        *,
        rebind: RebindMap,
        evidence: Mapping[str, Evidence],
        snapshot: str,
    ) -> Page:
        """rewritten 页再生成（§17.7）：正文逐字保留，只改证据编号与「出处」段。"""
        result = page.result
        if result is None:
            raise InputError(f"页面 {page.meta.id} 缺少 result.json，无法刷新人工接管页")
        old_snapshot = page.meta.snapshot
        items: list[Evidence] = []
        id_map: dict[str, str] = {}
        for item in result.evidence:
            new_id = rebind.get(item.id)
            if new_id is not None and new_id in evidence:
                # 重绑定是多对一的（内容相同的旧片段映射到同一新编号）：新编号只保留一次
                id_map[item.id] = new_id
                if all(existing.id != new_id for existing in items):
                    items.append(evidence[new_id])
        claims = [
            claim.model_copy(
                update={"evidence": _unique(id_map[x] for x in claim.evidence if x in id_map)}
            )
            for claim in result.claims
        ]
        new_result = result.model_copy(
            update={"evidence": items, "claims": claims, "snapshot": snapshot}
        )

        out: list[Section] = []
        for section in split_sections(page.body):
            if section.title_norm == _SOURCES_NORM:
                out.append(
                    Section(
                        section.title, _refresh_sources(section, rebind, old_snapshot, snapshot)
                    )
                )
                continue
            text, stale = _remap(section, dict(rebind))
            out.append(Section(section.title, text, STALE_MARKER if stale else ""))
        protection = page.meta.protection or PageProtection()
        digest = human_hash(s.text for s in out if s.title_norm != _SOURCES_NORM)
        meta = page.meta.model_copy(
            update={
                "snapshot": snapshot,
                "protection": protection.model_copy(update={"human_sha256": digest}),
            }
        )
        return Page(meta=meta, body=join_sections(out), result=new_result)

    def supplement(self, page: Page, title: str, section_md: str) -> Page:
        """追加或更新一个人工章节（CLI `wiki edit --mode supplement`）。"""
        current = page.meta.protection or PageProtection()
        if current.mode == "rewritten":
            raise InputError(
                "该页已整页人工接管（rewritten），不能再 supplement；"
                "请修改整页后重新 wiki edit --mode rewrite"
            )
        heading_text, heading_line, text = _parse_section(title, section_md)
        norm = normalize_title(heading_text)
        if norm == _SOURCES_NORM:
            raise InputError("「出处」是系统维护段，不能作为人工章节")
        sections = list(split_sections(page.body))
        new_section = Section(heading_text, f"{heading_line}\n\n{text}")
        index = next(
            (i for i, item in enumerate(sections) if item.title and item.title_norm == norm), None
        )
        if index is None:
            index = _sources_index(sections)
            sections.insert(index, new_section)
        else:
            sections[index] = new_section  # 标题与机器章节重名：人工版本替换之
        titles = list(current.human_sections)
        if norm not in {normalize_title(item) for item in titles}:
            titles.append(heading_text)
        human_norms = {normalize_title(item) for item in titles}
        digest = human_hash(s.text for s in sections if s.title and s.title_norm in human_norms)
        protection = PageProtection(mode="supplemented", human_sections=titles, human_sha256=digest)
        return Page(
            meta=page.meta.model_copy(update={"protection": protection}),
            body=join_sections(sections),
            result=page.result,
        )

    def rewrite(self, page: Page, body_md: str) -> Page:
        """整页人工接管（CLI `wiki edit --mode rewrite`）。

        可带 front matter，系统字段以页面为准；「出处」段由系统维护，不计入人工哈希。
        """
        stripped = body_md.lstrip("\ufeff\n")
        body = stripped
        if stripped.startswith("---"):
            try:
                _ignored, body = parse_front_matter(stripped)
            except InputError:
                body = stripped  # 以 --- 开头但不是 front matter（如分隔线）：按正文处理
        if not body.strip():
            raise InputError("rewrite 文件为空")
        _reject_markers(body, "整页正文")
        sections = split_sections(body)
        sources = next(
            (index for index, s in enumerate(sections) if s.title_norm == _SOURCES_NORM), None
        )
        if sources is not None and sources != len(sections) - 1:
            # 导出与站点把「出处」到文末当系统块；写在其后的内容会被静默丢弃
            raise InputError("rewrite 只接受人工内容写在「## 出处」之前：出处段必须是最后一节")
        digest = human_hash(s.text for s in sections if s.title_norm != _SOURCES_NORM)
        protection = PageProtection(mode="rewritten", human_sections=[], human_sha256=digest)
        return Page(
            meta=page.meta.model_copy(update={"protection": protection}),
            body=join_sections(sections),
            result=page.result,
        )

    def sync_back(
        self,
        page: Page,
        external_md: str,
        *,
        baseline_md: str = "",
        link_names: Mapping[str, str] | None = None,
    ) -> SyncReport:
        """导出 md 的外部改动并入人工章节（CLI `wiki sync-back`）。

        baseline_md 是该导出所依据版本的导出原文；只吸收相对基线有变化的章节。
        link_names：导出文件名 → page_id，用于把导出时改写过的站内链接还原。
        """
        external = split_sections(external_md)
        baseline = (
            {s.title_norm: s.text for s in split_sections(baseline_md)} if baseline_md else {}
        )
        base_preamble = baseline.get("", "")
        absorbed: list[str] = []
        ignored: list[str] = []
        sections = list(split_sections(page.body))
        candidates: list[Section] = []
        for section in external:
            if not section.title:
                continue
            if section.title_norm in SYSTEM_EXPORT_SECTIONS or section.title_norm == _SOURCES_NORM:
                ignored.append(section.title)
                continue
            base = baseline.get(section.title_norm)
            if base is not None and text_hash(base) == text_hash(section.text):
                continue  # 外部未改动
            text = _restore_links(section.text, link_names or {})
            current_text = next(
                (
                    item.text
                    for item in sections
                    if item.title and item.title_norm == section.title_norm
                ),
                None,
            )
            if current_text is not None and text_hash(current_text) == text_hash(text):
                continue  # 已吸收过（重复 sync-back 幂等）
            candidates.append(Section(section.title, text))
            absorbed.append(section.title)
        deleted = [
            title
            for title in baseline
            if title
            and title not in SYSTEM_EXPORT_SECTIONS
            and title != _SOURCES_NORM
            and title not in {s.title_norm for s in external}
        ]
        if candidates:
            current = page.meta.protection or PageProtection()
            human_norms = {normalize_title(item) for item in current.human_sections}
            for candidate in candidates:
                index = next(
                    (
                        i
                        for i, item in enumerate(sections)
                        if item.title and item.title_norm == candidate.title_norm
                    ),
                    None,
                )
                if index is None:
                    sections.insert(_sources_index(sections), candidate)
                else:
                    sections[index] = candidate
                if current.mode != "rewritten":
                    human_norms.add(candidate.title_norm)
            if current.mode == "rewritten":
                protection = current
            else:
                titles = [s.title for s in sections if s.title and s.title_norm in human_norms]
                protection = PageProtection(
                    mode="supplemented",
                    human_sections=titles,
                    human_sha256="",
                )
            digest = (
                human_hash(s.text for s in sections if s.title_norm != _SOURCES_NORM)
                if current.mode == "rewritten"
                else human_hash(s.text for s in sections if s.title and s.title_norm in human_norms)
            )
            protection = protection.model_copy(update={"human_sha256": digest})
            page = Page(
                meta=page.meta.model_copy(update={"protection": protection}),
                body=join_sections(sections),
                result=page.result,
            )
        preamble_changed = bool(base_preamble) and any(
            not s.title and text_hash(s.text) != text_hash(base_preamble) for s in external
        )
        return SyncReport(
            page=page,
            absorbed=absorbed,
            ignored=sorted(set(ignored)),
            deleted=sorted(deleted),
            preamble_changed=preamble_changed,
        )


# ---------------------------------------------------------------- 排序


def _full_order(
    old_secs: list[Section],
    new_secs: list[Section],
    is_human: Callable[[Section], bool],
    mapping: dict[str, str | None],
) -> list[Section]:
    """high 分级：以新草稿章节为骨架，把人工章节插回其原相邻章节之后。"""
    out: list[Section] = [section for section in new_secs if not is_human(section)]
    humans = [section for section in old_secs if is_human(section)]
    if not humans:
        return out
    matched: dict[int, int] = {}  # 旧章节下标 → 新章节对象
    used: set[int] = set()
    for old_index, old in enumerate(old_secs):
        if not old.title or is_human(old) or old.title_norm == _SOURCES_NORM:
            continue
        for new_index, new in enumerate(new_secs):
            if new_index not in used and new.title_norm == old.title_norm and not is_human(new):
                matched[old_index] = new_index
                used.add(new_index)
                break
    machine_total = sum(
        1 for s in old_secs if s.title and not is_human(s) and s.title_norm != _SOURCES_NORM
    )
    if machine_total and not matched:
        # unmerged：旧页结构全部变化，人工章节追加页尾（出处之前）
        target = _sources_index(out)
        for section in humans:
            carried = _human(section, mapping)
            out.insert(target, Section(carried.title, carried.text, UNMERGED_MARKER))
            target += 1
        return out

    placed: dict[int, int] = {}  # 旧人工章节下标 → 在 out 中的位置
    for old_index, section in enumerate(old_secs):
        if not is_human(section):
            continue
        carried = _human(section, mapping)
        anchor: int | None = None
        probe = old_index - 1
        while probe >= 0:
            if probe in placed:
                anchor = placed[probe]
                break
            if probe in matched:
                anchor = out.index(new_secs[matched[probe]])
                break
            probe -= 1
        if anchor is not None:
            target = anchor + 1
        elif out and not out[0].title:
            target = 1  # 没有可锚定的章节：放在前言之后
        else:
            target = 0
        out.insert(target, carried)
        placed = {key: (value + 1 if value >= target else value) for key, value in placed.items()}
        placed[old_index] = target
    return out


def _partial_order(
    old_secs: list[Section],
    new_secs: list[Section],
    is_human: Callable[[Section], bool],
    mapping: dict[str, str | None],
    is_affected: Callable[[str], bool],
) -> list[Section]:
    """medium 分级：按旧页顺序，未受影响的机器章节保留旧文，受影响的取新草稿。"""
    by_title: dict[str, list[int]] = {}
    for position, section in enumerate(new_secs):
        by_title.setdefault(section.title_norm, []).append(position)
    used: set[int] = set()

    def take(title_norm: str) -> int | None:
        for position in by_title.get(title_norm, []):
            if position in used or is_human(new_secs[position]):
                continue
            used.add(position)
            return position
        return None

    out: list[Section] = []
    aligned = 0
    machine_total = 0
    for old in old_secs:
        if is_human(old):
            out.append(_human(old, mapping))
            continue
        index = take(old.title_norm)
        if not old.title or old.title_norm == _SOURCES_NORM:
            # 前言与出处：出处始终取新草稿（列出新证据）；新草稿没有时保留旧文
            if index is None:
                text, stale = _remap(old, mapping)
                out.append(old if stale else Section(old.title, text))
            else:
                out.append(new_secs[index])
            continue
        machine_total += 1
        if index is None:
            continue  # 模型删改了该段：不携带
        aligned += 1
        if not is_affected(old.title_norm):
            text, stale = _remap(old, mapping)
            if not stale:
                out.append(Section(old.title, text))
                continue
            # 携带后出现失效引用 → 视为受影响，取新草稿
        out.append(new_secs[index])
    if machine_total and not aligned:
        # unmerged：见 _full_order；此处人工章节已按旧顺序在 out 中，只补标记
        return [Section(s.title, s.text, UNMERGED_MARKER) if is_human(s) else s for s in out]
    return out


def _remap(section: Section, mapping: dict[str, str | None]) -> tuple[str, bool]:
    """原样携带旧章节：证据编号按映射改写。返回 (新文本, 是否含失效引用)。"""
    if not mapping:
        return section.text, False
    stale = False

    def substitute(match: re.Match[str]) -> str:
        nonlocal stale
        new_id = mapping.get(match.group(1))
        if new_id is None:
            stale = True
            return match.group(0)
        return f"[{new_id}]"

    return _EVIDENCE_ID.sub(substitute, section.text), stale


def _human(section: Section, mapping: dict[str, str | None]) -> Section:
    """携带人工章节：失效引用保留并标 stale-section（§17.3）。"""
    text, stale = _remap(section, mapping)
    return Section(section.title, text, STALE_MARKER if stale else "")


def _refresh_sources(
    section: Section, rebind: RebindMap, old_snapshot: str, new_snapshot: str
) -> str:
    """rewritten 页的「出处」段：编号按映射改写、快照号前移、失效条目加注。

    多条旧证据映射到同一新编号时只保留第一条出处行（编号不能重复出现）。"""
    lines: list[str] = []
    emitted: set[str] = set()
    for line in section.text.split("\n"):
        match = _SOURCE_LINE.match(line)
        if match is not None:
            new_id = rebind.get(match.group(1))
            if new_id is None:
                line = f"{line.rstrip()}  · 已失效（当前快照中不存在）"
            elif new_id in emitted:
                continue
            else:
                emitted.add(new_id)
                line = line.replace(f"[{match.group(1)}]:", f"[{new_id}]:", 1)
        lines.append(line.replace(old_snapshot, new_snapshot))
    return "\n".join(lines)


def _unique(values: Iterable[str]) -> list[str]:
    """去重且保持顺序。"""
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value not in seen:
            seen.add(value)
            out.append(value)
    return out


# ---------------------------------------------------------------- 人工编辑辅助


def _parse_section(title: str, section_md: str) -> tuple[str, str, str]:
    """校验 note.md：只能是单个二级章节。返回 (标题, 标题行, 正文)。"""
    title_text = title.strip()
    if not title_text or "\n" in title_text or title_text.startswith("#"):
        raise InputError(f"章节标题非法: {title!r}（单行文本，不以 # 开头）")
    lines = section_md.strip("\n").split("\n")
    heading_line = f"## {title_text}"
    match = _USER_HEADING.match(lines[0])
    if match is not None:
        if normalize_title(match.group(1)) != normalize_title(title_text):
            raise InputError(
                f"note.md 首行标题「{match.group(1).strip()}」与 --section「{title_text}」不一致"
            )
        heading_line, title_text = lines[0], match.group(1)
        lines = lines[1:]
    body = "\n".join(lines).strip("\n")
    _reject_markers(body, "人工章节")
    in_fence = False
    for line in body.split("\n"):
        stripped = line.lstrip(" ")
        if stripped[:3] in ("```", "~~~"):
            in_fence = not in_fence
        elif not in_fence and _USER_HEADING.match(line):
            raise InputError(
                f"note.md 只能包含一个二级章节，发现多余标题「{line.strip()}」；"
                "每个章节单独一个文件、单独一次 wiki edit"
            )
    if not body.strip():
        raise InputError("note.md 章节正文为空")
    return title_text, heading_line, body


def _reject_markers(text: str, what: str) -> None:
    found = sorted({line.strip() for line in text.split("\n") if is_marker_line(line)})
    if found:
        raise InputError(f"{what}不得包含系统标记行: {', '.join(found)}（由系统在合并时写入）")


def _restore_links(text: str, link_names: Mapping[str, str]) -> str:
    if not link_names:
        return text

    def substitute(match: re.Match[str]) -> str:
        page_id = link_names.get(match.group(1))
        return f"]({page_id})" if page_id else match.group(0)

    return _LINK.sub(substitute, text)


def _sources_index(sections: list[Section]) -> int:
    """人工章节的插入位置：「出处」之前；没有出处段则页尾。"""
    for index, section in enumerate(sections):
        if section.title_norm == _SOURCES_NORM:
            return index
    return len(sections)


__all__ = [
    "SOURCES_TITLE",
    "SYSTEM_EXPORT_SECTIONS",
    "PageMerger",
    "SyncReport",
    "dump_page",
    "load_page",
    "refresh_snapshot",
]
