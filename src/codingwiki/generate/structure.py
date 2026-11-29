"""结构规划层（S40a，优化架构 v1.2 §18.2）。

三件事：
1. 确定性骨架：从 CoveragePlan + ModuleMap 生成 section 树，计划页面 100% 归位；
2. 模型草稿与三向合并：结构任务包 → 后端草稿 → 人工 wiki_plan 优先合并（宁多勿丢）；
3. 树序生成：按 section 前序重排任务，父导航域先于叶子页。

结构不参与证据体系：goal/hints 只影响「怎么组织与解释」，页面结论仍由代码证据支撑。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import yaml

from codingwiki.backends.protocol import BackendStatus, ModelBackend, TaskPacket
from codingwiki.config.loader import StrictLoader
from codingwiki.config.wiki_plan import load_wiki_plan, wiki_plan_path
from codingwiki.domain.facts import RepoFacts
from codingwiki.domain.module_map import ModuleMap
from codingwiki.domain.wiki import CoveragePlan, PageTask, PageType
from codingwiki.domain.wiki_plan import (
    StructureVerifyReport,
    WikiPlanConfig,
    WikiPlanPage,
    WikiSection,
)

if TYPE_CHECKING:
    from codingwiki.publish.store import FilesystemPageStore

_IMPORTANCE_RANK = {"high": 0, "medium": 1, "low": 2}
_MODULE_PREFIX = "module/"
_DOCS_SUMMARY_LIMIT = 8000

_SECTION_TITLES = {
    "root": "目录",
    "start": "开始",
    "architecture": "架构",
    "modules": "核心模块",
    "flows": "关键流程",
    "flows/detail": "关键业务流程",
    "flows/all": "全部流程",
    "interfaces": "接口参考",
    "concepts": "领域概念",
    "operations": "配置、构建与测试",
    "reference": "术语与参考",
    "other": "其他",
}
_SCOPE_TYPES = frozenset(
    {PageType.MODULE, PageType.INTERFACE, PageType.FLOW, PageType.FLOW_DETAIL, PageType.CONCEPT}
)


@dataclass(frozen=True)
class PageNavigation:
    """页面导航元数据（写入 front matter）。"""

    importance: str = "medium"
    related_pages: tuple[str, ...] = ()


@dataclass(frozen=True)
class StructureResult:
    config: WikiPlanConfig
    report: StructureVerifyReport
    used_draft: bool
    skipped: list[str]


class StructurePlanner:
    """确定性骨架构建器。同输入同输出，无 I/O。"""

    def skeleton(
        self, plan: CoveragePlan, module_map: ModuleMap, facts: RepoFacts
    ) -> WikiPlanConfig:
        tasks = {task.page_id: task for task in plan.tasks}
        related = _related_pages(tasks, module_map)
        specs = {
            page_id: _page_spec(task, related.get(page_id, []), module_map)
            for page_id, task in tasks.items()
        }
        buckets = _buckets(tasks)
        children: list[WikiSection] = []
        for key, pages in buckets.items():
            pages = _sorted_pages(pages, specs)
            if not pages:
                continue
            if key == "modules":
                module_children = _module_children(pages, specs)
                if module_children:
                    children.append(
                        WikiSection(
                            key="modules",
                            title=_SECTION_TITLES["modules"],
                            children=module_children,
                        )
                    )
                continue
            children.append(WikiSection(key=key, title=_SECTION_TITLES[key], pages=pages))
        root = WikiSection(key="root", title=_SECTION_TITLES["root"], children=children)
        assigned = _tree_pages([root])
        unsectioned = sorted(set(specs) - assigned)
        return WikiPlanConfig(
            pages=[specs[page] for page in sorted(specs)],
            sections=[root] if children else None,
            unsectioned=unsectioned,
        )


def merge(skeleton: WikiPlanConfig, draft: WikiPlanConfig, human: WikiPlanConfig) -> WikiPlanConfig:
    """人工优先三向合并（§18.2-3）：人工节点原样保留，模型/骨架补齐，宁多勿丢。"""
    sources = (human, draft, skeleton)
    indexes = [_section_index(config.sections) for config in sources]
    human_idx, draft_idx, skeleton_idx = indexes
    roots = [list(config.sections or []) for config in sources]
    if not any(roots):
        return skeleton
    root_nodes = [items[0] if items else None for items in roots]
    merged_root = _merge_node(
        root_nodes[0],
        root_nodes[1],
        root_nodes[2],
        human_idx,
        draft_idx,
        skeleton_idx,
    )

    chosen: dict[str, str] = {}
    for config in sources:
        for page, key in _assignments(config.sections).items():
            chosen.setdefault(page, key)
    human_unsectioned = set(human.unsectioned)
    for page in human_unsectioned:
        chosen.pop(page, None)

    inventory: dict[str, WikiPlanPage] = {}
    for config in (skeleton, draft, human):
        for item in config.pages:
            inventory[item.page] = item
    page_order = _page_order(sources, inventory)

    merged_keys = set(_section_index([merged_root]))
    for page, key in list(chosen.items()):
        if key not in merged_keys:
            chosen.pop(page)
    assigned_pages = [page for page in page_order if page in chosen]

    tree = _rebuild(merged_root, chosen, assigned_pages)
    tree_pages = _tree_pages([tree])
    unsectioned = list(
        dict.fromkeys(
            page
            for page in page_order
            if page in human_unsectioned or page not in chosen or page not in tree_pages
        )
    )
    pages = [inventory[page] for page in page_order if page in inventory]
    effective = (
        human
        if (human.sections or human.pages or human.notes or human.template or human.full_bilingual)
        else skeleton
    )
    return WikiPlanConfig(
        pages=pages,
        sections=[tree] if tree.children else None,
        unsectioned=unsectioned,
        notes=_dedupe([*human.notes, *draft.notes, *skeleton.notes]),
        template=effective.template,
        languages=effective.languages,
        full_bilingual=effective.full_bilingual,
    )


def navigation_map(config: WikiPlanConfig) -> dict[str, PageNavigation]:
    """page_id → 写入 front matter 的导航元数据。"""
    return {
        item.page: PageNavigation(
            importance=item.importance, related_pages=tuple(item.related_pages)
        )
        for item in config.pages
    }


def order_plan_by_structure(plan: CoveragePlan, config: WikiPlanConfig) -> CoveragePlan:
    """按 section 前序遍历重排任务（§18.2-4）；未挂树任务按原优先级排最后。"""
    tasks = {task.page_id: task for task in plan.tasks}
    ordered: list[PageTask] = []
    seen: set[str] = set()
    for page in _preorder_pages(config.sections):
        task = tasks.get(page)
        if task is not None and page not in seen:
            seen.add(page)
            ordered.append(task)
    for page in config.unsectioned:
        task = tasks.get(page)
        if task is not None and page not in seen:
            seen.add(page)
            ordered.append(task)
    rest = sorted(
        (task for page, task in tasks.items() if page not in seen),
        key=lambda task: (task.priority, task.page_id),
    )
    return plan.model_copy(update={"tasks": ordered + rest})


def prepare_structure(
    facts: RepoFacts,
    plan: CoveragePlan,
    module_map: ModuleMap,
    workdir: Path,
    backend: ModelBackend,
    repo_id: str,
    config_dir: str = "configs/repos",
    *,
    store: FilesystemPageStore | None = None,
    page_ids: set[str] | None = None,
    use_draft: bool = True,
) -> StructureResult:
    """骨架 → 模型草稿（失败回落）→ 人工优先合并 → 四条校验 → 可选入草稿区。"""
    from codingwiki.verify.structure import StructureVerifier

    effective = _restrict_plan(plan, page_ids)
    skipped = sorted(
        {task.page_id for task in plan.tasks} - {task.page_id for task in effective.tasks}
    )
    human = load_wiki_plan(wiki_plan_path(repo_id, config_dir))
    skeleton = StructurePlanner().skeleton(effective, module_map, facts)
    draft = (
        _draft_structure(facts, skeleton, workdir, backend, repo_id, store) if use_draft else None
    )
    merged = merge(skeleton, draft or WikiPlanConfig(), human)
    report = StructureVerifier(effective, facts, module_map).verify(merged)
    if store is not None and report.passed:
        store.stage_structure(merged, report)
    return StructureResult(
        config=merged,
        report=report,
        used_draft=draft is not None,
        skipped=skipped,
    )


# ---------------------------------------------------------------- 骨架


def _buckets(tasks: dict[str, PageTask]) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {}
    for page_id, task in tasks.items():
        buckets.setdefault(_bucket(task), []).append(page_id)
    return buckets


def _bucket(task: PageTask) -> str:
    if task.page_type in (PageType.HOME, PageType.OVERVIEW):
        return "start"
    if task.page_type is PageType.ARCHITECTURE:
        return "architecture"
    if task.page_type is PageType.MODULE:
        return "modules"
    if task.page_type is PageType.FLOW_DETAIL:
        return "flows/detail"
    if task.page_type is PageType.FLOW:
        return "flows/all"
    if task.page_type is PageType.INTERFACE:
        return "interfaces"
    if task.page_type is PageType.CONCEPT:
        return "concepts"
    if task.page_type in (PageType.CONFIG, PageType.BUILD, PageType.TEST):
        return "operations"
    if task.page_type is PageType.GLOSSARY:
        return "reference"
    return "other"


def _module_children(pages: list[str], specs: dict[str, WikiPlanPage]) -> list[WikiSection]:
    groups: dict[str, list[str]] = {}
    for page_id in pages:
        module = page_id[len(_MODULE_PREFIX) :]
        category = module.split("/", 1)[0] if "/" in module else "general"
        groups.setdefault(category, []).append(page_id)
    return [
        WikiSection(
            key=f"modules/{category}",
            title=f"模块：{category}",
            pages=_sorted_pages(groups[category], specs),
        )
        for category in sorted(groups)
    ]


def _page_spec(task: PageTask, related_pages: list[str], module_map: ModuleMap) -> WikiPlanPage:
    return WikiPlanPage(
        page=task.page_id,
        goal=task.title_hint,
        hints=_hints(task, module_map),
        scope=[task.scope] if task.scope else [],
        importance=_importance(task, module_map),
        related_pages=related_pages,
    )


def _importance(task: PageTask, module_map: ModuleMap) -> Literal["high", "medium", "low"]:
    if task.page_type in (
        PageType.HOME,
        PageType.OVERVIEW,
        PageType.ARCHITECTURE,
        PageType.FLOW_DETAIL,
    ):
        return "high"
    if task.page_type is PageType.MODULE:
        entry = module_map.entry(task.scope)
        degree = sum(
            1 for pair in module_map.collaborations if pair.a == task.scope or pair.b == task.scope
        )
        if (entry is not None and entry.layer == "L0") or degree >= 3:
            return "high"
        return "medium"
    if task.page_type in (
        PageType.FLOW,
        PageType.INTERFACE,
        PageType.CONCEPT,
        PageType.GLOSSARY,
    ):
        return "low"
    return "medium"


def _hints(task: PageTask, module_map: ModuleMap) -> list[str]:
    hints: list[str] = []
    if task.page_type is PageType.MODULE:
        entry = module_map.entry(task.scope)
        if entry is not None:
            if entry.layer:
                hints.append(f"layer={entry.layer}")
            if entry.build_targets:
                hints.append("build_targets=" + ",".join(entry.build_targets[:5]))
            hints.append(f"files={len(entry.files)}")
    elif task.page_type in (PageType.FLOW, PageType.FLOW_DETAIL):
        hints.append(f"entry={task.subject}")
    elif task.page_type is PageType.INTERFACE:
        hints.append(f"directory={task.scope}")
    elif task.page_type is PageType.CONCEPT:
        hints.append(f"concept={task.scope}")
    return hints


def _related_pages(tasks: dict[str, PageTask], module_map: ModuleMap) -> dict[str, list[str]]:
    page_ids = set(tasks)
    related: dict[str, list[str]] = {}
    module_pages = sorted(page_id for page_id in page_ids if page_id.startswith(_MODULE_PREFIX))
    if "architecture" in page_ids:
        architecture_links = list(module_pages[:5])
        if "overview" in page_ids:
            architecture_links.append("overview")
        related["architecture"] = _dedupe(architecture_links)
    if "overview" in page_ids:
        overview_links = list(module_pages[:5])
        if "architecture" in page_ids:
            overview_links.insert(0, "architecture")
        related["overview"] = _dedupe(overview_links)
    if "home" in page_ids and "overview" in page_ids:
        related["home"] = ["overview"]
    for page_id in module_pages:
        module = page_id[len(_MODULE_PREFIX) :]
        peers = sorted(
            pair.b if pair.a == module else pair.a
            for pair in module_map.collaborations
            if module in (pair.a, pair.b)
        )
        links = [f"module/{peer}" for peer in peers if f"module/{peer}" in page_ids][:5]
        if "architecture" in page_ids:
            links.append("architecture")
        related[page_id] = _dedupe(links)
    for page_id, task in tasks.items():
        if task.page_type is not PageType.FLOW_DETAIL:
            continue
        entry_path = task.subject.partition("::")[0]
        module = _module_for_path(entry_path, module_map)
        links = [f"module/{module}"] if module and f"module/{module}" in page_ids else []
        if "architecture" in page_ids:
            links.append("architecture")
        related[page_id] = _dedupe(links)
    return related


def _module_for_path(path: str, module_map: ModuleMap) -> str:
    for entry in module_map.entries:
        if path in entry.files:
            return entry.module_key
    return ""


# ---------------------------------------------------------------- 合并


def _section_index(sections: list[WikiSection] | None) -> dict[str, WikiSection]:
    index: dict[str, WikiSection] = {}

    def walk(node: WikiSection) -> None:
        index[node.key] = node
        for child in node.children:
            walk(child)

    for section in sections or []:
        walk(section)
    return index


def _assignments(sections: list[WikiSection] | None) -> dict[str, str]:
    assignments: dict[str, str] = {}

    def walk(node: WikiSection) -> None:
        for page in node.pages:
            assignments.setdefault(page, node.key)
        for child in node.children:
            walk(child)

    for section in sections or []:
        walk(section)
    return assignments


def _merge_node(
    human_node: WikiSection | None,
    draft_node: WikiSection | None,
    skeleton_node: WikiSection | None,
    human: dict[str, WikiSection],
    draft: dict[str, WikiSection],
    skeleton: dict[str, WikiSection],
) -> WikiSection:
    primary = human_node or draft_node or skeleton_node
    if primary is None:  # 调用点已保证至少一个来源存在，这里只做类型收窄
        raise ValueError("merge 节点至少需要一个来源")
    child_keys: list[str] = []
    for node in (human_node, draft_node, skeleton_node):
        if node is None:
            continue
        for child in node.children:
            if child.key not in child_keys:
                child_keys.append(child.key)
    children = [
        _merge_node(human.get(key), draft.get(key), skeleton.get(key), human, draft, skeleton)
        for key in child_keys
        if key in human or key in draft or key in skeleton
    ]
    return WikiSection(
        key=primary.key, title=primary.title, children=children, pages=list(primary.pages)
    )


def _page_order(
    sources: tuple[WikiPlanConfig, WikiPlanConfig, WikiPlanConfig],
    inventory: dict[str, WikiPlanPage],
) -> list[str]:
    order: list[str] = []
    for config in sources:
        for page in _preorder_pages(config.sections):
            if page not in order:
                order.append(page)
        for page in config.unsectioned:
            if page not in order:
                order.append(page)
    for page in sorted(inventory):
        if page not in order:
            order.append(page)
    return order


def _rebuild(node: WikiSection, chosen: dict[str, str], order: list[str]) -> WikiSection:
    pages = [page for page in node.pages if chosen.get(page) == node.key]
    pages += [page for page in order if chosen.get(page) == node.key and page not in pages]
    return WikiSection(
        key=node.key,
        title=node.title,
        children=[_rebuild(child, chosen, order) for child in node.children],
        pages=pages,
    )


def _preorder_pages(sections: list[WikiSection] | None) -> list[str]:
    pages: list[str] = []

    def walk(node: WikiSection) -> None:
        pages.extend(node.pages)
        for child in node.children:
            walk(child)

    for section in sections or []:
        walk(section)
    return pages


def _tree_pages(sections: list[WikiSection] | None) -> set[str]:
    return set(_preorder_pages(sections))


def _sorted_pages(pages: list[str], specs: dict[str, WikiPlanPage]) -> list[str]:
    return sorted(
        pages,
        key=lambda page: (_IMPORTANCE_RANK.get(specs[page].importance, 1), page),
    )


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


# ---------------------------------------------------------------- 草稿与校验


def _restrict_plan(plan: CoveragePlan, page_ids: set[str] | None) -> CoveragePlan:
    if page_ids is None:
        return plan
    return plan.model_copy(
        update={"tasks": [task for task in plan.tasks if task.page_id in page_ids]}
    )


def _draft_structure(
    facts: RepoFacts,
    skeleton: WikiPlanConfig,
    workdir: Path,
    backend: ModelBackend,
    repo_id: str,
    store: FilesystemPageStore | None,
) -> WikiPlanConfig | None:
    """结构任务包 → 后端草稿；任何失败返回 None（由调用方回落骨架）。"""
    root = store.root if store is not None else _default_wiki_root(repo_id)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    job_dir = root / "jobs" / f"{stamp}-structure-a1"
    try:
        context = job_dir / "context"
        output = job_dir / "output"
        context.mkdir(parents=True, exist_ok=True)
        output.mkdir(parents=True, exist_ok=True)
        (job_dir / "task.md").write_text(_task_md(), encoding="utf-8")
        (context / "skeleton.json").write_text(skeleton.model_dump_json(indent=2), encoding="utf-8")
        (context / "docs.md").write_text(_docs_summary(workdir), encoding="utf-8")
        (context / "coverage.json").write_text(
            json.dumps(_coverage(skeleton), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        packet = TaskPacket(
            workspace=job_dir,
            task_file=job_dir / "task.md",
            output_dir=output,
            timeout_s=600,
            metadata={
                "kind": "structure",
                "repo_id": facts.repo_id,
                "snapshot_id": facts.snapshot_id,
            },
        )
        result = backend.run(packet)
        if result.status is not BackendStatus.SUCCEEDED:
            return None
        path = output / "structure.yaml"
        if not path.is_file():
            return None
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=StrictLoader)
        if not isinstance(data, dict):
            return None
        return WikiPlanConfig.model_validate(data)
    except (OSError, ValueError, yaml.YAMLError):
        return None


def _default_wiki_root(repo_id: str) -> Path:
    base = Path(os.environ.get("CODINGWIKI_HOME", ".codingwiki")).resolve()
    return base / "wiki" / repo_id


def _task_md() -> str:
    return """# 任务：草拟 Wiki 结构树

## 目标

在给定骨架上调整导航结构，让读者按主题域找到页面。只允许：
1. 调整 section 标题与顺序；
2. 调整页面在 section 之间的归位；
3. 调整页面 importance（high / medium / low）与 related_pages。

## 硬性约束

- 不得新增、删除或改名任何页面（pages 必须与骨架完全一致）；
- section key 全树唯一，只能有一个根节点，树深不超过 3 级；
- 同一页面只能挂在一个 section；
- context/docs.md 只是组织提示，不是事实来源，不得据此写页面结论；
- 输出 output/structure.yaml，字段与 context/skeleton.json 相同。

## 输入

- context/skeleton.json：确定性骨架（与 output 同 schema）；
- context/docs.md：README / docs 摘要（仅 hints）；
- context/coverage.json：页面类型与数量统计。
"""


def _docs_summary(workdir: Path, limit: int = _DOCS_SUMMARY_LIMIT) -> str:
    if not workdir.is_dir():
        return ""
    candidates: list[Path] = []
    for name in ("README.md", "README.rst", "README.txt", "README"):
        path = workdir / name
        if path.is_file():
            candidates.append(path)
    docs = workdir / "docs"
    if docs.is_dir():
        candidates.extend(sorted(docs.rglob("*.md")))
    parts: list[str] = []
    used = 0
    for path in candidates:
        try:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[:40]
        except OSError:
            continue
        text = "\n".join(lines).strip()
        if not text:
            continue
        block = f"## {path.relative_to(workdir)}\n{text}\n"
        if used + len(block) > limit:
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts)


def _coverage(config: WikiPlanConfig) -> dict[str, object]:
    types: dict[str, int] = {}
    for item in config.pages:
        page_type = item.page.split("/", 1)[0]
        types[page_type] = types.get(page_type, 0) + 1
    return {
        "pages": len(config.pages),
        "by_type": dict(sorted(types.items())),
        "sections": len(_section_index(config.sections)),
    }


__all__ = [
    "PageNavigation",
    "StructurePlanner",
    "StructureResult",
    "merge",
    "navigation_map",
    "order_plan_by_structure",
    "prepare_structure",
]
