"""结构树校验（S40a，优化架构 v1.2 §18.3）。

四条确定性规则，只读，不调用模型：
- structure_page_exists：树内 / unsectioned 页面必须是计划页面；
- structure_tree_acyclic：单一根、key 唯一、深度 ≤3、页面不重复挂载；
- structure_full_coverage：计划页面必须挂树或显式 unsectioned；
- structure_scope_resolvable：有作用域的页面在快照内可解析。
"""

from __future__ import annotations

import hashlib

from codingwiki.domain.facts import RepoFacts
from codingwiki.domain.module_map import ModuleMap
from codingwiki.domain.wiki import CoveragePlan, PageType, VerifyIssue
from codingwiki.domain.wiki_plan import (
    STRUCTURE_VERSION,
    StructureVerifyReport,
    WikiPlanConfig,
    WikiSection,
)

_MAX_DEPTH = 3
_SCOPE_TYPES = frozenset(
    {PageType.MODULE, PageType.INTERFACE, PageType.FLOW, PageType.FLOW_DETAIL, PageType.CONCEPT}
)


class StructureVerifier:
    def __init__(self, plan: CoveragePlan, facts: RepoFacts, module_map: ModuleMap) -> None:
        self._plan = plan
        self._facts = facts
        self._module_map = module_map
        self._tasks = {task.page_id: task for task in plan.tasks}

    def verify(self, config: WikiPlanConfig) -> StructureVerifyReport:
        issues: list[VerifyIssue] = []
        plan_ids = set(self._tasks)
        tree_pages, tree_issues = _tree_issues(config)
        issues += tree_issues

        referenced = list(dict.fromkeys([*tree_pages, *config.unsectioned]))
        for page in referenced:
            if page not in plan_ids:
                issues.append(
                    VerifyIssue(
                        rule="structure_page_exists",
                        message=f"结构树引用了计划中不存在的页面 {page}",
                        suggestion="从 wiki_plan.yaml 的 sections 中删除该页面，或先加入覆盖计划",
                    )
                )
        missing = sorted(plan_ids - set(referenced))
        if missing:
            issues.append(
                VerifyIssue(
                    rule="structure_full_coverage",
                    message=(
                        f"{len(missing)} 个计划页面既未挂树也未标 unsectioned："
                        + "、".join(missing[:10])
                    ),
                    suggestion="把页面放进某个 section，或写入 unsectioned 显式豁免",
                )
            )
        for page in referenced:
            task = self._tasks.get(page)
            if task is None or task.page_type not in _SCOPE_TYPES:
                continue
            if not self._scope_files(task.page_id):
                issues.append(
                    VerifyIssue(
                        rule="structure_scope_resolvable",
                        message=f"页面 {page} 的作用域在快照中无法解析",
                        suggestion="检查 wiki_plan.yaml 中该页面的 scope，或重新抽取事实",
                    )
                )
        failed = any(issue.severity == "error" for issue in issues)
        return StructureVerifyReport(
            status="failed" if failed else "passed",
            issues=issues,
            structure_version=STRUCTURE_VERSION,
            structure_sha256=structure_sha256(config),
        )

    def _scope_files(self, page_id: str) -> list[str]:
        from codingwiki.generate.plan import scope_files

        task = self._tasks.get(page_id)
        if task is None:
            return []
        return scope_files(task, self._facts, self._module_map)


def structure_sha256(config: WikiPlanConfig) -> str:
    return hashlib.sha256(config.model_dump_json().encode("utf-8")).hexdigest()


def _tree_issues(config: WikiPlanConfig) -> tuple[list[str], list[VerifyIssue]]:
    sections = list(config.sections or [])
    issues: list[VerifyIssue] = []
    if len(sections) > 1:
        issues.append(
            VerifyIssue(
                rule="structure_tree_acyclic",
                message=f"section 树有 {len(sections)} 个根节点，必须只有一个根",
                suggestion="把多个根节点收拢到一个根下，或删掉多余根",
            )
        )
    keys: set[str] = set()
    pages: list[str] = []
    seen_pages: set[str] = set()

    def walk(node: WikiSection, depth: int) -> None:
        if depth > _MAX_DEPTH:
            issues.append(
                VerifyIssue(
                    rule="structure_tree_acyclic",
                    message=f"section {node.key} 超过最大深度 {_MAX_DEPTH}",
                    suggestion="把更深的 section 平铺到上一级",
                )
            )
        if node.key in keys:
            issues.append(
                VerifyIssue(
                    rule="structure_tree_acyclic",
                    message=f"section key 重复: {node.key}",
                    suggestion="为每个 section 使用唯一 key",
                )
            )
        keys.add(node.key)
        for page in node.pages:
            if page in seen_pages:
                issues.append(
                    VerifyIssue(
                        rule="structure_tree_acyclic",
                        message=f"页面在 section 树中重复挂载: {page}",
                        suggestion="每个页面只保留一个挂载位置",
                    )
                )
                continue
            seen_pages.add(page)
            pages.append(page)
        for child in node.children:
            walk(child, depth + 1)

    for section in sections:
        walk(section, 1)
    overlap = sorted(set(pages) & set(config.unsectioned))
    if overlap:
        issues.append(
            VerifyIssue(
                rule="structure_tree_acyclic",
                message="页面同时出现在树内与 unsectioned：" + "、".join(overlap[:5]),
                suggestion="从 unsectioned 或 section 中删除重复页面",
            )
        )
    return pages, issues


__all__ = ["StructureVerifier", "structure_sha256"]
