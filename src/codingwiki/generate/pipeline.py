"""生成流水线（计划文档 9.4、9.8.3；架构文档 v0.4 13.3；优化架构 v1.1 §17.3 / §17.6 / §17.7）。

单任务流程：任务包 → 模型后端 → 解析输出 → 校验 → 失败则带 errors.json 重试
（最多 max_rounds 次）→ 通过则 stage 草稿；仍失败标记 failed，不覆盖旧页面。

S39 增量：复用页做快照刷新；人工接管页不走模型；受保护页与中分级变更走三向合并后重新校验。
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from codingwiki.backends.protocol import BackendStatus, ModelBackend, TaskPacket
from codingwiki.domain.facts import RepoFacts
from codingwiki.domain.front_matter import parse_front_matter
from codingwiki.domain.graph import GraphDoc, GraphKind
from codingwiki.domain.module_map import ModuleMap
from codingwiki.domain.sections import normalize_title, split_sections
from codingwiki.domain.wiki import (
    CoveragePlan,
    Page,
    PageDeps,
    PageProtection,
    PageStatus,
    PageTask,
    PageType,
    TaskFacts,
    TaskMeta,
    VerifyIssue,
    VerifyReport,
)
from codingwiki.errors import InputError
from codingwiki.generate.cluster import build_module_map
from codingwiki.generate.graphs import (
    assemble_model_graph,
    extract_mermaid_blocks,
    module_deps_graph,
    sequence_graph_from_calls,
)
from codingwiki.generate.incremental import (
    GRADE_HIGH,
    GRADE_LOW,
    GRADE_MEDIUM,
    EvidenceRebinder,
    changed_files,
    evidence_refs,
)
from codingwiki.generate.package import TaskPackageBuilder
from codingwiki.generate.plan import scope_files
from codingwiki.generate.structure import PageNavigation
from codingwiki.publish.merge import PageMerger, dump_page, load_page, refresh_snapshot
from codingwiki.publish.store import FilesystemPageStore
from codingwiki.verify.graphs import GraphVerifier
from codingwiki.verify.verifier import STRICT_AT_GENERATION, PageVerifier

# S39：人工段冲突类规则——模型无法修复，合并失败即抛输入错误（退出码 2，优化架构 §7.5）
HUMAN_RULES = frozenset({"human_section_preserved", "protection_mode_legal"})
_EVIDENCE_REF = re.compile(r"\[(E\d+)\]")
_SOURCES_NORM = normalize_title("出处")


@dataclass(frozen=True)
class _OldPage:
    """草稿区的旧页：合并与复用刷新的输入。"""

    page_id: str
    page_text: str
    result_text: str
    meta: TaskMeta
    page: Page
    deps: PageDeps | None

    @property
    def protection(self) -> PageProtection | None:
        return self.page.meta.protection

    @property
    def rewritten(self) -> bool:
        protection = self.protection
        return protection is not None and protection.mode == "rewritten"


class TaskOutcome:
    """单个任务的流水线结果。"""

    def __init__(
        self,
        task: PageTask,
        status: PageStatus,
        attempts: int,
        report: VerifyReport | None = None,
        reused: bool = False,
    ) -> None:
        self.task = task
        self.status = status
        self.attempts = attempts
        self.report = report
        self.reused = reused

    @property
    def ok(self) -> bool:
        return self.status in (PageStatus.DRAFT, PageStatus.VERIFIED)


class GeneratePipeline:
    def __init__(
        self,
        backend: ModelBackend,
        builder: TaskPackageBuilder,
        verifier: PageVerifier,
        store: FilesystemPageStore,
        max_rounds: int = 3,
        backend_name: str = "mock",
        model_name: str = "",
        max_workers: int = 1,
        navigation: dict[str, PageNavigation] | None = None,
    ) -> None:
        self._backend = backend
        self._builder = builder
        self._verifier = verifier
        self._store = store
        self._max_rounds = max(1, max_rounds)
        self._backend_name = backend_name
        self._model_name = model_name
        self._max_workers = max(1, max_workers)
        self._navigation = navigation or {}
        self._merger = PageMerger()
        self._deps_cache: dict[str, PageDeps] | None = None

    def run_task(
        self,
        task: PageTask,
        facts: RepoFacts,
        related_pages: list[str] | None = None,
        module_map: ModuleMap | None = None,
    ) -> TaskOutcome:
        if task.reuse:
            kept = self._reuse(task, facts, module_map)
            if isinstance(kept, TaskOutcome):
                return kept
            task = kept  # 管线复核未通过：升级为 medium 重生成（带合并与重绑定）
        return self._generate(task, facts, related_pages, module_map)

    def run_plan(self, plan: CoveragePlan, facts: RepoFacts) -> list[TaskOutcome]:
        module_map = build_module_map(facts)
        all_page_ids = {t.page_id for t in plan.tasks} | set(self._store.list_drafts())
        related_by_page = {
            task.page_id: _related_pages(task, all_page_ids, facts, module_map)
            for task in plan.tasks
        }

        def run(task: PageTask) -> TaskOutcome:
            return self.run_task(
                task, facts, related_pages=related_by_page[task.page_id], module_map=module_map
            )

        if self._max_workers > 1:
            # 真实模型生成以网络等待为主；页面写入互不重叠，可安全并发（S17 提速）
            with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
                return list(executor.map(run, plan.tasks))
        return [run(task) for task in plan.tasks]

    # ---------------------------------------------------------------- 内部

    # ---------------------------------------------------------------- S39 增量

    def _reuse(
        self, task: PageTask, facts: RepoFacts, module_map: ModuleMap | None
    ) -> TaskOutcome | PageTask:
        """复用判定落地的最后一道闸（优化架构 §17.6）。

        同快照：直接复用；跨快照：人工段不得引用变更点、刷新后必须重新通过校验，
        两项都成立才做快照刷新（正文逐字节不变），否则返回升级后的任务交给重生成。
        """
        old = self._load_old(task.page_id)
        if old is None:
            return TaskOutcome(task, PageStatus.VERIFIED, attempts=0, reused=True)
        if old.meta.snapshot_id == facts.snapshot_id and not self._navigation_dirty(old):
            return TaskOutcome(task, PageStatus.VERIFIED, attempts=0, reused=True)
        upgraded = task.model_copy(update={"reuse": False, "change_grade": GRADE_MEDIUM})
        old_deps = old.deps or self._build_deps(old.meta, facts, task, module_map, old.page_text)
        delta = set(changed_files(old_deps, facts))
        if task.change_grade == GRADE_LOW and _human_cites(old, delta):
            return upgraded
        text, result_text = refresh_snapshot(
            old.page_text, old.result_text, old.meta.snapshot_id, facts.snapshot_id
        )
        meta = old.meta.model_copy(update={"snapshot_id": facts.snapshot_id})
        text, result_text = self._with_navigation(text, result_text, meta)
        report = self._verifier.verify(text, result_text, meta)
        if report.status != "passed":
            # 复验失败一律升级重生成：依赖未变（change_grade 为空）与 low 分级共用同一条
            # 逃生路径，避免历史草稿因新规则或证据失效而整页 FAILED。
            return upgraded
        deps = self._carried_deps(old, facts)
        self._store.stage(text, result_text, report, meta, deps=deps)
        return TaskOutcome(task, PageStatus.VERIFIED, attempts=0, reused=True)

    def _generate(
        self,
        task: PageTask,
        facts: RepoFacts,
        related_pages: list[str] | None,
        module_map: ModuleMap | None,
    ) -> TaskOutcome:
        old = self._load_old(task.page_id)
        if old is not None and old.rewritten:
            return self._regen_rewritten(task, facts, old, module_map)
        # 三向合并在两种情况下启用：旧页带人工段；中分级变更（段级替换，最小影响）
        old_protection = old.protection if old is not None else None
        protected = old_protection is not None
        partial = task.change_grade == GRADE_MEDIUM
        previous_errors: list[VerifyIssue] | None = None
        last_report: VerifyReport | None = None
        for attempt in range(1, self._max_rounds + 1):
            packet = self._builder.build(
                task,
                facts,
                related_pages=related_pages,
                attempt=attempt,
                previous_errors=previous_errors,
                module_map=module_map,
            )
            backend_result = self._backend.run(packet)
            if backend_result.status is not BackendStatus.SUCCEEDED:
                previous_errors = [
                    VerifyIssue(
                        rule="backend_failed",
                        message=(
                            f"后端状态 {backend_result.status.value}: "
                            f"{backend_result.error or backend_result.stderr or '无详情'}"
                        ),
                    )
                ]
                continue

            page_path = packet.output_dir / "page.md"
            result_path = packet.output_dir / "result.json"
            if not page_path.is_file() or not result_path.is_file():
                previous_errors = [
                    VerifyIssue(
                        rule="output_missing",
                        message="output/ 中缺少 page.md 或 result.json",
                        suggestion="按任务要求写 output/page.md 与 output/result.json",
                    )
                ]
                continue

            page_text = page_path.read_text(encoding="utf-8")
            result_text = result_path.read_text(encoding="utf-8")
            meta = self._read_meta(packet)
            declared = _declared_protection(page_text)
            if declared is not None:
                # S39：人工段只能经 wiki edit / sync-back 写入，模型声明一律不采信
                previous_errors = [
                    VerifyIssue(
                        rule="draft_protection_declared",
                        message=f"模型草稿声明了 protection.mode={declared}",
                        suggestion="删除 front matter 中的 protection 块；人工章节由系统合并时保留",
                    )
                ]
                last_report = _failed_report(task.page_id, previous_errors)
                continue
            page_text, result_text = self._with_navigation(page_text, result_text, meta)
            report = self._verifier.verify(page_text, result_text, meta)
            report = _enforce_strict(report)
            last_report = report
            if report.status == "passed":
                # S38：页校验通过后做图校验；error 与页校验同语义，进修复循环
                graph_issues, graphs = self._check_graphs(
                    task, page_text, facts, module_map, packet
                )
                graph_errors = [i for i in graph_issues if i.severity == "error"]
                if graph_errors:
                    previous_errors = graph_errors
                    last_report = report.model_copy(
                        update={"issues": list(report.issues) + graph_issues}
                    )
                    continue
                final_text, final_result, final_meta, final_report = (
                    page_text,
                    result_text,
                    meta,
                    report,
                )
                if old is not None and (protected or partial):
                    final_text, final_result, final_meta, final_report = self._merge_page(
                        old, task, facts, page_text, result_text, meta
                    )
                    conflicts = [
                        i
                        for i in final_report.issues
                        if i.severity == "error" and i.rule in HUMAN_RULES
                    ]
                    if conflicts:
                        raise InputError(
                            f"页面 {task.page_id} 人工段合并冲突："
                            + "; ".join(i.message for i in conflicts)
                            + "。旧页未被覆盖，请用 wiki edit 修正人工章节后重试"
                        )
                    last_report = final_report
                    if final_report.status != "passed":
                        previous_errors = _errors(final_report)
                        continue
                self._store.stage(
                    final_text,
                    final_result,
                    final_report,
                    final_meta,
                    deps=self._build_deps(final_meta, facts, task, module_map, final_text),
                    graphs=graphs,
                )
                return TaskOutcome(task, PageStatus.DRAFT, attempts=attempt, report=last_report)
            previous_errors = _errors(report)

        # 9.8.3：修复失败不覆盖旧页面，只记录失败状态
        return TaskOutcome(
            task,
            PageStatus.FAILED,
            attempts=self._max_rounds,
            report=last_report,
        )

    def _regen_rewritten(
        self, task: PageTask, facts: RepoFacts, old: _OldPage, module_map: ModuleMap | None
    ) -> TaskOutcome:
        """rewritten 页再生成（§17.7）：不走模型，只重绑定证据并刷新出处段。"""
        if old.page.result is None:
            raise InputError(f"页面 {task.page_id} 的旧页缺少 result.json，无法刷新人工接管页")
        packet = self._builder.build(task, facts, attempt=1)
        meta = self._read_meta(packet)
        rebind = self._rebinder(facts).rebind(old.page.result.evidence, meta)
        page = self._merger.rewrite_refresh(
            old.page,
            rebind=rebind.mapping,
            evidence=rebind.evidence,
            snapshot=facts.snapshot_id,
        )
        text, result_text = dump_page(page)
        text, result_text = self._with_navigation(text, result_text, rebind.meta)
        report = self._verifier.verify(text, result_text, rebind.meta)
        if report.status != "passed":
            return TaskOutcome(task, PageStatus.FAILED, attempts=0, report=report)
        self._store.stage(
            text,
            result_text,
            report,
            rebind.meta,
            deps=self._build_deps(rebind.meta, facts, task, module_map, text),
        )
        return TaskOutcome(task, PageStatus.DRAFT, attempts=0, report=report)

    def _merge_page(
        self,
        old: _OldPage,
        task: PageTask,
        facts: RepoFacts,
        page_text: str,
        result_text: str,
        meta: TaskMeta,
    ) -> tuple[str, str, TaskMeta, VerifyReport]:
        """三向合并并对合并页重新校验（§17.3）。"""
        if old.page.result is None:
            raise InputError(f"页面 {task.page_id} 的旧页缺少 result.json，无法合并")
        rebind = self._rebinder(facts).rebind(old.page.result.evidence, meta)
        old_items = {item.id: item for item in old.page.result.evidence}
        delta = set(changed_files(old.deps, facts)) if old.deps is not None else set()
        old_sections = split_sections(old.page.body)

        def affected(title_norm: str) -> bool:
            section = next((s for s in old_sections if s.title_norm == title_norm), None)
            if section is None:
                return True
            for ref in set(_EVIDENCE_REF.findall(section.text)):
                item = old_items.get(ref)
                if ref in rebind.changed or item is None or item.file in delta:
                    return True
            return False

        merged = self._merger.merge(
            old.page,
            load_page(page_text, result_text),
            rebind=rebind.mapping,
            evidence=rebind.evidence,
            full=task.change_grade == GRADE_HIGH,
            affected=affected,
        )
        merged_text, merged_result = dump_page(merged)
        merged_text, merged_result = self._with_navigation(merged_text, merged_result, rebind.meta)
        return (
            merged_text,
            merged_result,
            rebind.meta,
            self._verifier.verify(merged_text, merged_result, rebind.meta),
        )

    def _navigation_dirty(self, old: _OldPage) -> bool:
        """同快照复用时，导航元数据（importance / related_pages）是否需要刷新。"""
        nav = self._navigation.get(old.page_id)
        if nav is None:
            return False
        return old.page.meta.importance != nav.importance or list(
            old.page.meta.related_pages
        ) != list(nav.related_pages)

    def _with_navigation(self, page_text: str, result_text: str, meta: TaskMeta) -> tuple[str, str]:
        """把结构规划层的导航元数据写进 front matter（校验前完成，保证哈希一致）。"""
        nav = self._navigation.get(meta.page_id)
        if nav is None:
            return page_text, result_text
        try:
            page = load_page(page_text, result_text)
        except (InputError, ValueError):
            return page_text, result_text
        updates: dict[str, object] = {}
        if page.meta.importance != nav.importance:
            updates["importance"] = nav.importance
        if list(page.meta.related_pages) != list(nav.related_pages):
            updates["related_pages"] = list(nav.related_pages)
        if not updates:
            return page_text, result_text
        updated = page.model_copy(update={"meta": page.meta.model_copy(update=updates)})
        return dump_page(updated)

    def _load_old(self, page_id: str) -> _OldPage | None:
        """读草稿区旧页；页面缺失返回 None，front matter 损坏则如实报错（不静默覆盖）。"""
        loaded = self._store.load_draft(page_id)
        meta = self._store.draft_meta(page_id)
        if loaded is None or meta is None:
            return None
        page = load_page(*loaded)
        if page.result is None:
            return None
        return _OldPage(page_id, loaded[0], loaded[1], meta, page, self._deps().get(page_id))

    def _deps(self) -> dict[str, PageDeps]:
        if self._deps_cache is None:
            self._deps_cache = self._store.load_deps()
        return self._deps_cache

    def _rebinder(self, facts: RepoFacts) -> EvidenceRebinder:
        return EvidenceRebinder(facts, self._builder.read_text)

    @staticmethod
    def _read_meta(packet: TaskPacket) -> TaskMeta:
        return TaskMeta.model_validate_json(
            (packet.workspace / "meta.json").read_text(encoding="utf-8")
        )

    def _carried_deps(self, old: _OldPage, facts: RepoFacts) -> PageDeps:
        """复用页的依赖记录：快照号与 blob 前移；正文不变所以 evidence_refs 沿用。"""
        base = old.deps
        if base is None:
            return self._build_deps(old.meta, facts, page_text=old.page_text)
        blobs = facts.blob_by_path
        return PageDeps(
            page_id=base.page_id,
            snapshot_id=facts.snapshot_id,
            files={path: blobs[path] for path in base.files if path in blobs},
            symbols=base.symbols,
            evidence_ids=base.evidence_ids,
            prompt_version=base.prompt_version,
            backend=base.backend,
            model=base.model,
            evidence_refs=base.evidence_refs or evidence_refs(old.page_text, old.meta),
        )

    def _check_graphs(
        self,
        task: PageTask,
        page_text: str,
        facts: RepoFacts,
        module_map: ModuleMap | None,
        packet: TaskPacket,
    ) -> tuple[list[VerifyIssue], list[tuple[GraphDoc, list[VerifyIssue]]]]:
        """S38 图示体系：按页面类型装配图产物并校验（优化架构 v1.1 §16.4）。

        返回 (全部图校验问题, [(GraphDoc, 该图的问题)])；error 问题触发修复循环，
        warning 问题随页面入草稿区。"""
        if task.page_type not in (PageType.ARCHITECTURE, PageType.FLOW_DETAIL):
            return [], []
        if module_map is None:
            module_map = build_module_map(facts)
        verifier = GraphVerifier(facts, module_map)
        issues: list[VerifyIssue] = []
        results: list[tuple[GraphDoc, list[VerifyIssue]]] = []

        def add(doc: GraphDoc) -> None:
            doc_issues = verifier.verify(doc)
            results.append((doc, doc_issues))
            issues.extend(doc_issues)

        if task.page_type is PageType.ARCHITECTURE:
            add(module_deps_graph(module_map, page_id=task.page_id))
        kind: GraphKind = "architecture" if task.page_type is PageType.ARCHITECTURE else "sequence"
        blocks = extract_mermaid_blocks(page_text)
        for idx, block in enumerate(blocks, start=1):
            try:
                model_doc = assemble_model_graph(
                    task.page_id, kind, block, graph_id=f"model-{kind}-{idx}"
                )
            except ValueError as exc:
                issues.append(
                    VerifyIssue(
                        rule="graph_renderable",
                        message=f"页面正文的 mermaid 块 {idx} 无法解析: {exc}",
                        suggestion="只使用 flowchart TD、ID[标签]、-->、subgraph…end 语法",
                    )
                )
                continue
            add(model_doc)
        if task.page_type is PageType.FLOW_DETAIL and not blocks:
            # 确定性降级：无模型图时由任务包调用事实组 sequence 图（§16.4）
            task_facts = self._load_task_facts(packet)
            add(sequence_graph_from_calls(task.page_id, task.subject, task_facts.calls))
        if task.page_type is PageType.FLOW_DETAIL:
            issues.extend(verifier.verify_flow_steps(page_text, task.page_id))
        return issues, results

    @staticmethod
    def _load_task_facts(packet: TaskPacket) -> TaskFacts:
        path = packet.workspace / "context" / "facts.json"
        if not path.is_file():
            return TaskFacts()
        try:
            return TaskFacts.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:
            return TaskFacts()

    def _build_deps(
        self,
        meta: TaskMeta,
        facts: RepoFacts,
        task: PageTask | None = None,
        module_map: ModuleMap | None = None,
        page_text: str = "",
    ) -> PageDeps:
        blob_by_path = facts.blob_by_path
        dep_files: dict[str, str] = {}
        for ev in meta.evidence:
            sha = blob_by_path.get(ev.file)
            if sha:
                dep_files[ev.file] = sha
        # S17 §15.3：聚合页的依赖登记页面作用域，用于 C1 覆盖与 stale 判定
        if task is not None:
            for path in scope_files(task, facts, module_map):
                sha = blob_by_path.get(path)
                if sha:
                    dep_files[path] = sha
        symbols = sorted({ev.symbol for ev in meta.evidence if ev.symbol})
        return PageDeps(
            page_id=meta.page_id,
            snapshot_id=meta.snapshot_id,
            files=dep_files,
            symbols=symbols,
            evidence_ids=[ev.id for ev in meta.evidence],
            prompt_version=meta.prompt_version,
            backend=self._backend_name,
            model=self._model_name,
            # S39：正文实际引用的证据定位，供变更分级与增量复算
            evidence_refs=evidence_refs(page_text, meta) if page_text else [],
        )


def _declared_protection(page_text: str) -> str | None:
    """模型草稿 front matter 里声明的 protection.mode（generated 视同未声明）。"""
    try:
        page_meta, _body = parse_front_matter(page_text)
    except InputError:
        return None  # front matter 本身不合法：由校验器报 front_matter_invalid
    protection = page_meta.protection
    if protection is None or protection.mode == "generated":
        return None
    return protection.mode


def _failed_report(page_id: str, issues: list[VerifyIssue]) -> VerifyReport:
    """后端输出被整体拒绝时的校验报告（供失败状态与日志引用）。"""
    return VerifyReport(
        page_id=page_id,
        status="failed",
        issues=issues,
        verifier_version=self_verifier_version(),
        page_sha256="",
        result_sha256="",
    )


def self_verifier_version() -> str:
    from codingwiki.verify.verifier import VERIFIER_VERSION

    return VERIFIER_VERSION


def _enforce_strict(report: VerifyReport) -> VerifyReport:
    """生成期把 STRICT_AT_GENERATION 规则的 warning 提升为 error（存量草稿复验不受影响）。"""
    if not any(i.rule in STRICT_AT_GENERATION for i in report.issues):
        return report
    issues = [
        i.model_copy(update={"severity": "error"}) if i.rule in STRICT_AT_GENERATION else i
        for i in report.issues
    ]
    return report.model_copy(update={"status": "failed", "issues": issues})


def _errors(report: VerifyReport) -> list[VerifyIssue]:
    return [i for i in report.issues if i.severity == "error"] or list(report.issues)


def _human_cites(old: _OldPage, delta: set[str]) -> bool:
    """人工段是否引用了变更文件内的证据（§17.6 管线复核①）。"""
    protection = old.protection
    result = old.page.result
    if protection is None or result is None or not delta:
        return False
    sections = split_sections(old.page.body)
    if protection.mode == "rewritten":
        human = [s for s in sections if s.title_norm != _SOURCES_NORM]
    else:
        norms = {normalize_title(title) for title in protection.human_sections}
        human = [s for s in sections if s.title and s.title_norm in norms]
    files = {item.id: item.file for item in result.evidence}
    return any(files.get(ref) in delta for s in human for ref in _EVIDENCE_REF.findall(s.text))


def _related_pages(
    task: PageTask,
    all_page_ids: set[str],
    facts: RepoFacts,
    module_map: ModuleMap,
) -> list[str]:
    """相关页面：模块页挂同目录接口页与协作模块页；接口页挂所在模块页；其余附系统页。"""
    related: list[str] = []
    if task.page_type is PageType.MODULE:
        module_dirs = {_parent_dir(path) for path in scope_files(task, facts, module_map)}
        related = sorted(
            pid
            for pid in all_page_ids
            if pid.startswith("interface/")
            and ("." if pid == "interface/root" else pid[len("interface/") :]) in module_dirs
        )[:10]
        # S37：协作模块互链（ModuleMap.collaborations）
        peers = sorted(
            pair.b if pair.a == task.scope else pair.a
            for pair in module_map.collaborations
            if pair.a == task.scope or pair.b == task.scope
        )
        related += [f"module/{peer}" for peer in peers if f"module/{peer}" in all_page_ids][:5]
    elif task.page_type is PageType.INTERFACE:
        files = [file for file in facts.files if _parent_dir(file.path) == task.scope]
        module_page = ""
        if files:
            path_to_module: dict[str, str] = {}
            for entry in module_map.entries:
                for path in entry.files:
                    path_to_module.setdefault(path, entry.module_key)
            module = path_to_module.get(files[0].path, "")
            module_page = f"module/{module}" if module else ""
        if module_page and module_page in all_page_ids:
            related = [module_page]
    if "overview" in all_page_ids and task.page_id != "overview":
        related.append("overview")
    return related


def _parent_dir(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else "."


__all__ = ["HUMAN_RULES", "GeneratePipeline", "TaskOutcome"]
