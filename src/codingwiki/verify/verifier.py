"""页面校验器（计划文档 9.6.3、9.8；架构文档 v0.4 13.3；优化架构 v1.1 §17.8）。

不调用大模型，只做确定性检查。规则分五组：
格式 / 结构 / 证据 / 语义 / 内容。任一 error 即 failed。
证据匹配用空白规范化精确匹配（4.5.2：行号只作提示，片段才是依据）。

S39：人工干预保护四条规则（protection_mode_legal / human_section_preserved /
human_evidence_stale / code_block_location）；机器内容规则只作用于机器章节，
人工章节不参与。没有人工章节的页面，校验行为与此前逐条相同。
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from codingwiki.domain.facts import RepoFacts
from codingwiki.domain.front_matter import parse_front_matter
from codingwiki.domain.sections import (
    STALE_MARKER,
    Section,
    human_hash,
    join_sections,
    normalize_title,
    split_sections,
)
from codingwiki.domain.wiki import (
    PageMeta,
    PageProtection,
    PageResult,
    PageType,
    TaskMeta,
    VerifyIssue,
    VerifyReport,
)
from codingwiki.errors import InputError

VERIFIER_VERSION = "verify-v1"

# S39：这些规则对存量草稿只告警；管线在生成期把它们提升为 error（§17.8）
STRICT_AT_GENERATION = frozenset({"code_block_location"})

_FUZZY_WORDS = ("大概", "应该是", "也许", "据说")
_PLACEHOLDER_PHRASES = (
    "详细语义需人工评审",
    "以签名为准",
    "详见代码",
    "相关处理",
    "大概",
    "可能",
)
_EVIDENCE_REF = re.compile(r"\[(E\d+)\]")
_INTERNAL_LINK = re.compile(
    r"\[[^\]]*\]\(((?:module|interface|flow|flow-detail|concept|config|build|test|overview|home|architecture|glossary|howto|adr|file)/[^)\s]+)\)"
)
_BODY_MIN_CHARS = 200
_BODY_MAX_CHARS = 8000
_READABLE_FLOORS = {
    PageType.MODULE: 600,
    PageType.OVERVIEW: 800,
    PageType.ARCHITECTURE: 800,
    PageType.HOME: 400,
    PageType.INTERFACE: 300,
    PageType.FLOW: 400,
    PageType.FLOW_DETAIL: 600,  # S37：关键流程结构化页
    PageType.CONCEPT: 300,  # S37：概念页
    PageType.CONFIG: 300,
    PageType.BUILD: 300,
    PageType.TEST: 300,
    PageType.GLOSSARY: 300,
}
_REQUIRED_SECTIONS: dict[PageType, tuple[tuple[str, ...], ...]] = {
    PageType.MODULE: (
        ("职责边界",),
        ("关键数据结构", "关键结构"),
        ("对外入口", "公共入口"),
        ("依赖与影响", "依赖"),
        ("出处",),
    ),
    PageType.OVERVIEW: (
        ("项目画像", "项目概览", "概览"),
        ("架构分层", "架构"),
        ("核心模块", "模块"),
        ("出处",),
    ),
    PageType.ARCHITECTURE: (
        ("分层",),
        ("模块关系", "模块"),
        ("关键约束", "约束"),
        ("典型调用链", "调用链"),
        ("出处",),
    ),
    PageType.HOME: (
        ("导航",),
        ("仓库画像", "画像", "概览"),
        ("出处",),
    ),
    PageType.INTERFACE: (
        ("公共入口", "对外入口", "签名"),
        ("参数与返回", "参数"),
        ("调用方", "依赖"),
        ("出处",),
    ),
    PageType.FLOW: (
        ("触发入口", "入口"),
        ("步骤", "流程"),
        ("关键数据结构", "结构"),
        ("出处",),
    ),
    PageType.FLOW_DETAIL: (
        ("流程概览", "流程"),
        ("步骤", "阶段"),
        ("分支",),
        ("出处",),
    ),
    PageType.CONCEPT: (
        ("定义",),
        ("相关术语", "术语"),
        ("出处",),
    ),
    PageType.CONFIG: (("配置项", "配置"), ("影响范围", "默认值"), ("出处",)),
    PageType.BUILD: (("构建系统", "构建"), ("主要目标", "目标"), ("运行入口", "运行"), ("出处",)),
    PageType.TEST: (("测试框架", "框架"), ("主要测试", "测试"), ("运行方式", "运行"), ("出处",)),
    PageType.GLOSSARY: (("术语",), ("出处",)),
}
_HEADING = re.compile(r"^##\s+(.+)$", re.MULTILINE)
_SOURCES_NORM = normalize_title("出处")
# 源码定位：`路径/文件.扩展名:行号`（行号前可带 L）；排除 URL 里的 主机:端口
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_LOCATION = re.compile(r"(?<![\w/.:-])(?:[\w.-]+/)*[\w.-]+\.[A-Za-z0-9]{1,8}:L?\d+")


class PageVerifier:
    """对单个页面做机械校验。需要事实库与工作树文本。"""

    def __init__(
        self,
        facts: RepoFacts,
        workdir: Path,
        known_pages: set[str] | None = None,
    ) -> None:
        self._facts = facts
        self._workdir = workdir.resolve()
        self._known_pages = known_pages or set()
        self._symbol_names = {s.name for f in facts.files for s in f.symbols}
        self._symbol_names |= {s.qualified_name for f in facts.files for s in f.symbols}
        self._file_texts: dict[str, str] = {}

    def verify(self, page_text: str, result_text: str, meta: TaskMeta) -> VerifyReport:
        issues: list[VerifyIssue] = []

        result = self._parse_result(result_text, issues)
        page_meta, body = self._parse_page(page_text, issues)
        protection = page_meta.protection if page_meta is not None else None
        layout = _Layout.build(body, protection)

        if result is not None:
            issues += self._check_result_consistency(result, meta)
            issues += self._check_evidence_closure(page_text, result, meta, layout.stale_refs)
            issues += self._check_evidence_against_snapshot(result)
            issues += self._check_symbols_exist(result)
        if page_meta is not None:
            issues += self._check_meta_consistency(page_meta, meta)
            if layout.sections:
                known = {e.id for e in result.evidence} if result is not None else set()
                issues += self._check_protection(protection, layout, known)
        if body is not None:
            issues += self._check_content(body, machine=layout.machine_body)
            if meta.quality_profile == "readable" and layout.has_machine:
                issues += self._check_readable_quality(
                    layout.machine_body, meta, headings=layout.headings
                )
            issues += self._check_code_location(body)
        return self._report(meta.page_id, issues, page_text, result_text)

    # ---------------------------------------------------------------- 格式与结构

    def _parse_result(self, result_text: str, issues: list[VerifyIssue]) -> PageResult | None:
        try:
            return PageResult.model_validate_json(result_text)
        except ValueError as exc:
            issues.append(
                VerifyIssue(
                    rule="result_json_invalid",
                    message=f"result.json 不符合契约: {exc}",
                    suggestion="按 schema 重写 result.json，只含 page_id/snapshot/claims/"
                    "evidence/unknowns/questions",
                )
            )
            return None

    def _parse_page(
        self, page_text: str, issues: list[VerifyIssue]
    ) -> tuple[PageMeta | None, str | None]:
        if not page_text.strip():
            issues.append(VerifyIssue(rule="page_empty", message="page.md 不存在或为空"))
            return None, None
        try:
            meta_obj, body = parse_front_matter(page_text)
        except InputError as exc:
            if "protection" in str(exc):
                # S39：protection 块自身不满足 §17.1 不变量，按保护规则报错
                issues.append(
                    VerifyIssue(
                        rule="protection_mode_legal",
                        message=str(exc),
                        suggestion=(
                            "generated 的 human_sections 必须为空；supplemented 必须列出"
                            "人工章节；rewritten 的 human_sections 为空且带 human_sha256"
                        ),
                    )
                )
                return None, None
            issues.append(
                VerifyIssue(
                    rule="front_matter_invalid",
                    message=str(exc),
                    suggestion="补齐 front matter 必填字段：id/type/title/snapshot/status/"
                    "coverage_level/evidence_count/generated_by/prompt_version/format_version",
                )
            )
            return None, None
        if not body.strip():
            issues.append(VerifyIssue(rule="page_body_empty", message="页面正文为空"))
            return meta_obj, None
        return meta_obj, body

    def _check_result_consistency(self, result: PageResult, meta: TaskMeta) -> list[VerifyIssue]:
        issues: list[VerifyIssue] = []
        if result.page_id != meta.page_id:
            issues.append(
                VerifyIssue(
                    rule="page_id_mismatch",
                    message=f"result.page_id={result.page_id} 与任务 {meta.page_id} 不一致",
                    suggestion=f"把 page_id 改为 {meta.page_id}",
                )
            )
        if result.snapshot != meta.snapshot_id:
            issues.append(
                VerifyIssue(
                    rule="snapshot_mismatch",
                    message=f"result.snapshot={result.snapshot} 与任务 {meta.snapshot_id} 不一致",
                    suggestion=f"把 snapshot 改为 {meta.snapshot_id}",
                )
            )
        return issues

    def _check_meta_consistency(self, page_meta: PageMeta, meta: TaskMeta) -> list[VerifyIssue]:
        issues: list[VerifyIssue] = []
        if page_meta.id != meta.page_id:
            issues.append(
                VerifyIssue(
                    rule="front_matter_id_mismatch",
                    message=f"front matter id={page_meta.id} 与任务 {meta.page_id} 不一致",
                    suggestion=f"把 id 改为 {meta.page_id}",
                )
            )
        if page_meta.type is not meta.page_type:
            issues.append(
                VerifyIssue(
                    rule="front_matter_type_mismatch",
                    message=f"front matter type={page_meta.type} 与任务 {meta.page_type} 不一致",
                    suggestion=f"把 type 改为 {meta.page_type.value}",
                )
            )
        if page_meta.snapshot != meta.snapshot_id:
            issues.append(
                VerifyIssue(
                    rule="front_matter_snapshot_mismatch",
                    message=(
                        f"front matter snapshot={page_meta.snapshot} "
                        f"与任务 {meta.snapshot_id} 不一致"
                    ),
                    suggestion=f"把 snapshot 改为 {meta.snapshot_id}",
                )
            )
        return issues

    # ---------------------------------------------------------------- 证据

    def _check_evidence_closure(
        self,
        page_text: str,
        result: PageResult,
        meta: TaskMeta,
        stale_refs: frozenset[str] = frozenset(),
    ) -> list[VerifyIssue]:
        issues: list[VerifyIssue] = []
        result_ids = {e.id for e in result.evidence}

        # 页面 [En] ⊆ result.evidence（带 stale-section 标记的人工章节除外，由
        # _check_protection 降级为 human_evidence_stale 告警）
        for ref in sorted(set(_EVIDENCE_REF.findall(page_text))):
            if ref in stale_refs:
                continue
            if ref not in result_ids:
                issues.append(
                    VerifyIssue(
                        rule="page_evidence_missing_in_result",
                        message=f"页面引用了 [{ref}]，但 result.json 的 evidence 中没有",
                        evidence_id=ref,
                        suggestion=f"在 result.json 的 evidence 中补 {ref}，或从页面删除该引用",
                    )
                )
        # claims.evidence ⊆ result.evidence
        for claim in result.claims:
            for ref in claim.evidence:
                if ref not in result_ids:
                    issues.append(
                        VerifyIssue(
                            rule="claim_evidence_missing",
                            message=f"结论 {claim.id} 引用了 result.json 中不存在的证据 {ref}",
                            claim_id=claim.id,
                            evidence_id=ref,
                            suggestion=f"把 {claim.id} 的 evidence 改为已声明的编号",
                        )
                    )
        # result.evidence ⊆ meta.evidence，且 quote 未被篡改
        meta_by_id = {e.id: e for e in meta.evidence}
        for ev in result.evidence:
            expected = meta_by_id.get(ev.id)
            if expected is None:
                issues.append(
                    VerifyIssue(
                        rule="evidence_not_in_task",
                        message=f"证据 {ev.id} 不在任务包 meta.json 中",
                        evidence_id=ev.id,
                        suggestion="只能引用任务包提供的证据编号",
                    )
                )
                continue
            if _normalize_ws(ev.quote) != _normalize_ws(expected.quote):
                issues.append(
                    VerifyIssue(
                        rule="evidence_quote_tampered",
                        message=f"证据 {ev.id} 的 quote 与任务包不一致",
                        evidence_id=ev.id,
                        suggestion="quote 必须逐字复制任务包 snippets/ 中的片段",
                    )
                )
            if ev.file != expected.file:
                issues.append(
                    VerifyIssue(
                        rule="evidence_file_tampered",
                        message=f"证据 {ev.id} 的 file={ev.file} 与任务包 {expected.file} 不一致",
                        evidence_id=ev.id,
                        suggestion=f"把 file 改回 {expected.file}",
                    )
                )
        return issues

    def _check_evidence_against_snapshot(self, result: PageResult) -> list[VerifyIssue]:
        issues: list[VerifyIssue] = []
        for ev in result.evidence:
            text = self._load_file(ev.file)
            if text is None:
                issues.append(
                    VerifyIssue(
                        rule="evidence_file_missing",
                        message=f"证据 {ev.id} 的文件 {ev.file} 不在快照工作树中",
                        evidence_id=ev.id,
                        suggestion="确认文件路径与快照一致",
                    )
                )
                continue
            if _normalize_ws(ev.quote) not in _normalize_ws(text):
                issues.append(
                    VerifyIssue(
                        rule="evidence_quote_not_found",
                        message=f"证据 {ev.id} 的片段在 {ev.file} 中找不到（允许空白差异）",
                        evidence_id=ev.id,
                        suggestion=f"从 {ev.file} 第 {ev.line_hint} 行附近重新逐字摘录片段",
                    )
                )
        return issues

    def _check_symbols_exist(self, result: PageResult) -> list[VerifyIssue]:
        issues: list[VerifyIssue] = []
        for ev in result.evidence:
            if ev.symbol and ev.symbol not in self._symbol_names:
                issues.append(
                    VerifyIssue(
                        rule="symbol_not_in_facts",
                        message=f"证据 {ev.id} 引用的符号 {ev.symbol} 不在事实库中",
                        evidence_id=ev.id,
                        suggestion="删除该结论或标为未确认",
                    )
                )
        return issues

    # ---------------------------------------------------------------- 人工保护（S39）

    def _check_protection(
        self, protection: PageProtection | None, layout: _Layout, known_refs: set[str]
    ) -> list[VerifyIssue]:
        """§17.1 不变量 + 人工段逐字存在（规范化哈希）+ 失效引用降级为告警。"""
        issues: list[VerifyIssue] = []
        if protection is None or protection.mode == "generated":
            # 声明了人工章节之外，正文里不允许出现系统标记
            stray = [s.title or "（前言）" for s in layout.sections if s.marker]
            if stray:
                issues.append(
                    VerifyIssue(
                        rule="protection_mode_legal",
                        message=f"页面未声明人工章节，却有章节带了系统标记：{'、'.join(stray)}",
                        suggestion="删除正文里的 codingwiki:stale-section / unmerged 注释",
                    )
                )
            return issues
        if protection.mode == "rewritten":
            digest = human_hash(s.text for s in layout.sections if s.title_norm != _SOURCES_NORM)
            if digest != protection.human_sha256:
                issues.append(
                    VerifyIssue(
                        rule="human_section_preserved",
                        message="rewritten 页正文与人工接管时不一致（规范化哈希不同）",
                        suggestion="整页正文由人工维护；需要改动请用 wiki edit --mode rewrite",
                    )
                )
        else:
            listed = {normalize_title(title): title for title in protection.human_sections}
            missing = [title for norm, title in listed.items() if norm not in layout.by_title]
            if missing:
                issues.append(
                    VerifyIssue(
                        rule="protection_mode_legal",
                        message=f"protection 列出的人工章节在正文中不存在：{'、'.join(missing)}",
                        suggestion="补回该章节，或从 protection.human_sections 中移除",
                    )
                )
            stray = [
                s.title or "（前言）"
                for s in layout.sections
                if s.marker and s.title_norm not in listed
            ]
            if stray:
                # 失效 / 未合并标记只允许出现在人工章节上，否则机器章节可借它绕过出处闭合
                issues.append(
                    VerifyIssue(
                        rule="protection_mode_legal",
                        message=f"机器章节带了人工章节专用的系统标记：{'、'.join(stray)}",
                        suggestion="删除这些章节前的 codingwiki:stale-section / unmerged 注释",
                    )
                )
            digest = human_hash(
                s.text for s in layout.sections if s.title and s.title_norm in listed
            )
            if digest != protection.human_sha256:
                issues.append(
                    VerifyIssue(
                        rule="human_section_preserved",
                        message="人工章节与登记时不一致（规范化哈希不同）",
                        suggestion="人工章节只能经 wiki edit / wiki sync-back 修改",
                    )
                )
        for ref in sorted(layout.stale_refs - known_refs):
            issues.append(
                VerifyIssue(
                    rule="human_evidence_stale",
                    message=f"人工章节保留了已失效的证据引用 [{ref}]",
                    severity="warning",
                    evidence_id=ref,
                    suggestion="核对后用 wiki edit 改写该段；原文保留到人工确认",
                )
            )
        return issues

    def _check_code_location(self, body: str) -> list[VerifyIssue]:
        """非 mermaid 代码围栏块必须带 `路径:行号` 定位（§15.4 规则③）。

        定位可写在围栏信息串，或围栏前两个非空行内。存量草稿只告警；
        管线在生成期把本规则提升为 error。
        """
        issues: list[VerifyIssue] = []
        lines = body.splitlines()
        index = 0
        while index < len(lines):
            fence = _FENCE.match(lines[index])
            if fence is None:
                index += 1
                continue
            marker, info = fence.group(1), fence.group(2)
            closing = re.compile(
                r"^ {0,3}" + re.escape(marker[0]) + "{" + str(len(marker)) + r",}[ \t]*$"
            )
            end = index + 1
            while end < len(lines) and not closing.match(lines[end]):
                end += 1
            if not info.strip().startswith("mermaid"):
                context = info
                taken = 0
                cursor = index - 1
                while cursor >= 0 and taken < 2:
                    candidate = lines[cursor].strip()
                    if not candidate:
                        cursor -= 1
                        continue
                    if _FENCE.match(lines[cursor]):
                        break  # 上一个代码块内部，不算定位行
                    context += "\n" + candidate
                    taken += 1
                    cursor -= 1
                if not _LOCATION.search(context):
                    issues.append(
                        VerifyIssue(
                            rule="code_block_location",
                            message=f"第 {index + 1} 行的代码块缺少 路径:行号 定位",
                            severity="warning",
                            suggestion="在围栏前一行或围栏信息串写明来源，如 `src/app/main.py:12`",
                        )
                    )
            index = end + 1
        return issues

    # ---------------------------------------------------------------- 内容

    def _check_readable_quality(
        self, body: str, meta: TaskMeta, headings: Sequence[str] | None = None
    ) -> list[VerifyIssue]:
        """人可读页面的质量门（架构文档 v0.7 §17.3）：结构、字数、密度、占位语。

        只作用于机器章节；必需段按整页标题判断（人工版本替换机器章节同样满足结构）。
        """
        issues: list[VerifyIssue] = []
        plain = _strip_code_and_evidence(body)
        headings = _HEADING.findall(body) if headings is None else headings
        for alternatives in _REQUIRED_SECTIONS.get(meta.page_type, ()):
            if not any(word in heading for heading in headings for word in alternatives):
                issues.append(
                    VerifyIssue(
                        rule="required_section_missing",
                        message=f"缺少必需结构段：{' / '.join(alternatives)}",
                        suggestion=f"补上「## {alternatives[0]}」段并写实质内容",
                    )
                )

        floor = _READABLE_FLOORS.get(meta.page_type, 300)
        length = len(plain)
        if length < floor:
            issues.append(
                VerifyIssue(
                    rule="readable_body_too_short",
                    message=f"{meta.page_type.value} 页正文 {length} 字，低于下限 {floor} 字",
                    suggestion="补充职责边界、关键结构与依赖关系，不要只列符号",
                )
            )

        refs = len(_EVIDENCE_REF.findall(plain))
        required = (length + 199) // 200
        if refs < required:
            issues.append(
                VerifyIssue(
                    rule="evidence_density_low",
                    message=f"正文 {length} 字只有 {refs} 个 [E]，要求至少 {required} 个",
                    suggestion="为每段结论补 [E编号]，或删掉没有证据的泛泛描述",
                )
            )

        for phrase in _PLACEHOLDER_PHRASES:
            if phrase in plain:
                issues.append(
                    VerifyIssue(
                        rule="placeholder_phrase",
                        message=f"正文出现占位语「{phrase}」",
                        suggestion="改成具体职责/调用/数据结构描述；没有证据就写入未确认事项",
                    )
                )

        if meta.page_type is PageType.MODULE:
            one_liner = next((line for line in body.splitlines() if "一句话职责" in line), "")
            if "包含" in one_liner and "符号" in one_liner:
                issues.append(
                    VerifyIssue(
                        rule="responsibility_boilerplate",
                        message="一句话职责写成了「包含 N 个符号」，没有说明解决什么问题",
                        suggestion="改成「本模块负责 …，为 … 提供 …」的职责句",
                    )
                )
        return issues

    def _check_content(self, body: str, machine: str | None = None) -> list[VerifyIssue]:
        """模糊词 / 字数只看机器章节（machine 为空串表示整页人工，跳过）；链接看整页。"""
        issues: list[VerifyIssue] = []
        machine = body if machine is None else machine
        plain = _strip_code_and_evidence(machine)
        for word in _FUZZY_WORDS:
            if word in plain:
                issues.append(
                    VerifyIssue(
                        rule="fuzzy_word",
                        message=f"正文出现无依据模糊词「{word}」",
                        suggestion="改为有证据支撑的确定表述，或写入未确认事项",
                    )
                )
        for link in sorted(set(_INTERNAL_LINK.findall(body))):
            if link not in self._known_pages:
                issues.append(
                    VerifyIssue(
                        rule="broken_internal_link",
                        message=f"内部链接 {link} 的目标页面不存在",
                        severity="warning",
                        suggestion="修正链接或先移除",
                    )
                )
        if not machine.strip():
            return issues
        length = len(plain)
        if length < _BODY_MIN_CHARS or length > _BODY_MAX_CHARS:
            issues.append(
                VerifyIssue(
                    rule="body_length",
                    message=f"正文长度 {length} 不在 {_BODY_MIN_CHARS}~{_BODY_MAX_CHARS} 区间",
                    severity="warning",
                    suggestion="太长则拆分，太短则补证据",
                )
            )
        return issues

    # ---------------------------------------------------------------- 内部

    def _load_file(self, path: str) -> str | None:
        if path in self._file_texts:
            return self._file_texts[path]
        file_path = (self._workdir / path).resolve()
        if not str(file_path).startswith(str(self._workdir)):
            return None
        try:
            text = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        self._file_texts[path] = text
        return text

    def _report(
        self, page_id: str, issues: list[VerifyIssue], page_text: str, result_text: str
    ) -> VerifyReport:
        failed = any(issue.severity == "error" for issue in issues)
        return VerifyReport(
            page_id=page_id,
            status="failed" if failed else "passed",
            issues=issues,
            verifier_version=VERIFIER_VERSION,
            page_sha256=_sha256(page_text),
            result_sha256=_sha256(result_text),
        )


@dataclass(frozen=True)
class _Layout:
    """正文按人工 / 机器章节的划分（S39）。

    machine_body：移除人工章节后的机器视图，没有人工章节时与正文逐字相同；
    stale_refs：带 stale-section 标记的章节内的证据引用。
    """

    sections: tuple[Section, ...]
    machine_body: str
    headings: tuple[str, ...]
    stale_refs: frozenset[str]
    by_title: dict[str, Section]
    has_machine: bool  # 是否存在机器内容（整页人工接管后为 False）

    @classmethod
    def build(cls, body: str | None, protection: PageProtection | None = None) -> _Layout:
        if body is None:
            return cls((), "", (), frozenset(), {}, False)
        sections = tuple(split_sections(body))
        human: set[str] = set()
        if protection is not None and protection.mode == "rewritten":
            human = {s.title_norm for s in sections if s.title_norm != _SOURCES_NORM}
        elif protection is not None and protection.mode == "supplemented":
            human = {normalize_title(title) for title in protection.human_sections}
        machine = body
        if human:
            # 机器内容 = 既非人工、也非「出处」的章节；rewritten 页机器内容为空
            machine = join_sections(
                [s for s in sections if s.title_norm not in human and s.title_norm != _SOURCES_NORM]
            )
        stale = frozenset(
            ref
            for section in sections
            if section.marker == STALE_MARKER
            for ref in _EVIDENCE_REF.findall(section.text)
        )
        return cls(
            sections=sections,
            machine_body=machine,
            headings=tuple(m.group(1) for m in _HEADING.finditer(body)),
            stale_refs=stale,
            by_title={s.title_norm: s for s in sections if s.title},
            has_machine=bool(machine.strip()),
        )


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_code_and_evidence(body: str) -> str:
    """去掉代码块与出处块，只留叙述文字做模糊词/字数检查。"""
    text = re.sub(r"```[\s\S]*?```", " ", body)
    text = re.sub(r"^## 出处[\s\S]*$", " ", text, flags=re.MULTILINE)
    return text


__all__ = ["STRICT_AT_GENERATION", "VERIFIER_VERSION", "PageVerifier"]
