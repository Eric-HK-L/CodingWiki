"""S40a 测试：结构规划层、四条结构校验、页面引用图谱与发布门禁。

单元：WikiPlanConfig 不变量、加载器、确定性骨架、人工优先三向合并、树序重排、
四条 structure_* 规则、WikiGraphBuilder、导航元数据。
集成：结构草稿入区 + 发布写 structure.json/graph.json + 门禁拒绝路径。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

from codingwiki.config.wiki_plan import load_wiki_plan, wiki_plan_path
from codingwiki.domain.facts import CallFact, FileFacts, RepoFacts, SymbolFact, SymbolKind
from codingwiki.domain.graph import WikiGraph, WikiPageLinks
from codingwiki.domain.module_map import ModuleMap
from codingwiki.domain.wiki import (
    CoveragePlan,
    Page,
    PageDeps,
    PageMeta,
    PageResult,
    PageTask,
    PageType,
    TaskMeta,
    VerifyReport,
)
from codingwiki.domain.wiki_plan import (
    WikiPlanConfig,
    WikiPlanPage,
    WikiSection,
)
from codingwiki.errors import ConfigFormatError, ConfigValidationError, InputError
from codingwiki.generate.cluster import build_module_map
from codingwiki.generate.plan import CoveragePlanner
from codingwiki.generate.structure import (
    StructurePlanner,
    merge,
    navigation_map,
    order_plan_by_structure,
)
from codingwiki.publish import FilesystemPageStore
from codingwiki.publish.graph import WikiGraphBuilder
from codingwiki.publish.store import check_graph_gate
from codingwiki.verify.structure import StructureVerifier, structure_sha256

# ---------------------------------------------------------------- fixture 工具


def _symbol(path: str, name: str, line: int = 1) -> SymbolFact:
    return SymbolFact(
        symbol_id=f"{path}::{name}@{line}",
        name=name,
        qualified_name=name,
        kind=SymbolKind.FUNCTION,
        path=path,
        line=line,
        end_line=line + 2,
    )


def _file(path: str, **kwargs: object) -> FileFacts:
    return FileFacts(path=path, language="c", blob_sha256=f"sha-{path}", **kwargs)  # type: ignore[arg-type]


def _facts() -> RepoFacts:
    calls = [
        CallFact(
            path="src/a/a1.c",
            line=index + 1,
            caller=f"src/a/a1.c::fa@{index + 1}",
            callee="fb",
            targets=["src/b/b1.c::fb@1"],
        )
        for index in range(6)
    ]
    return RepoFacts(
        repo_id="r",
        snapshot_id="r@rev1",
        revision="rev1",
        extractor_version="facts-v1",
        files=[
            _file(
                "src/a/a1.c",
                symbols=[_symbol("src/a/a1.c", f"fa{index}", index + 1) for index in range(6)],
                calls=calls,
            ),
            _file("src/b/b1.c", symbols=[_symbol("src/b/b1.c", "fb", 1)]),
        ],
    )


def _skeleton() -> tuple[RepoFacts, CoveragePlan, ModuleMap, WikiPlanConfig]:
    facts = _facts()
    module_map = build_module_map(facts)
    plan = CoveragePlanner().plan(facts, {}, module_map)
    config = StructurePlanner().skeleton(plan, module_map, facts)
    return facts, plan, module_map, config


def _section(config: WikiPlanConfig, key: str) -> WikiSection:
    index: dict[str, WikiSection] = {}

    def walk(node: WikiSection) -> None:
        index[node.key] = node
        for child in node.children:
            walk(child)

    for root in config.sections or []:
        walk(root)
    return index[key]


# ---------------------------------------------------------------- 领域模型与加载


def test_page_ids_unique() -> None:
    with pytest.raises(ValueError, match="page 必须唯一"):
        WikiPlanConfig(pages=[WikiPlanPage(page="a"), WikiPlanPage(page="a")])


def test_section_key_unique() -> None:
    with pytest.raises(ValueError, match="section key 重复"):
        WikiPlanConfig(
            sections=[
                WikiSection(
                    key="root",
                    title="r",
                    children=[WikiSection(key="a", title="a"), WikiSection(key="a", title="a2")],
                )
            ]
        )


def test_section_depth_limit() -> None:
    leaf = WikiSection(key="l3", title="l3")
    deep = WikiSection(
        key="l2", title="l2", children=[WikiSection(key="l3", title="l3", children=[leaf])]
    )
    with pytest.raises(ValueError, match="深度超过"):
        WikiPlanConfig(sections=[WikiSection(key="root", title="r", children=[deep])])


def test_page_duplicate_mount_rejected() -> None:
    with pytest.raises(ValueError, match="重复挂载"):
        WikiPlanConfig(
            sections=[
                WikiSection(
                    key="root",
                    title="r",
                    children=[WikiSection(key="a", title="a", pages=["p"])],
                    pages=["p"],
                )
            ]
        )


def test_unsectioned_overlap_rejected() -> None:
    with pytest.raises(ValueError, match="同时出现在树内与 unsectioned"):
        WikiPlanConfig(
            sections=[WikiSection(key="root", title="r", pages=["p"])], unsectioned=["p"]
        )


def test_load_wiki_plan_missing_returns_empty(tmp_path: Path) -> None:
    assert load_wiki_plan(tmp_path / "missing.yaml") == WikiPlanConfig()


def test_load_wiki_plan_valid(tmp_path: Path) -> None:
    path = tmp_path / "wiki_plan.yaml"
    path.write_text(
        "pages:\n- page: module/src/a\n  importance: high\n"
        "sections:\n- key: root\n  title: 目录\n  pages: [module/src/a]\n",
        encoding="utf-8",
    )
    config = load_wiki_plan(path)
    assert config.pages[0].importance == "high"
    assert config.sections is not None and config.sections[0].pages == ["module/src/a"]


def test_load_wiki_plan_invalid_yaml(tmp_path: Path) -> None:
    path = tmp_path / "wiki_plan.yaml"
    path.write_text("sections: [\n", encoding="utf-8")
    with pytest.raises(ConfigFormatError):
        load_wiki_plan(path)


def test_load_wiki_plan_unknown_field(tmp_path: Path) -> None:
    path = tmp_path / "wiki_plan.yaml"
    path.write_text("pages: []\nunknown: 1\n", encoding="utf-8")
    with pytest.raises(ConfigValidationError):
        load_wiki_plan(path)


def test_wiki_plan_path_layout(tmp_path: Path) -> None:
    assert wiki_plan_path("r", tmp_path) == tmp_path / "r" / "wiki_plan.yaml"


# ---------------------------------------------------------------- 确定性骨架


def test_skeleton_covers_every_plan_page() -> None:
    facts, plan, module_map, config = _skeleton()
    assert config.page_ids == {task.page_id for task in plan.tasks}
    assert config.unsectioned == []
    report = StructureVerifier(plan, facts, module_map).verify(config)
    assert report.status == "passed", [issue.message for issue in report.issues]


def test_skeleton_deterministic() -> None:
    facts, plan, module_map, config = _skeleton()
    again = StructurePlanner().skeleton(plan, module_map, facts)
    assert again.model_dump_json() == config.model_dump_json()


def test_skeleton_module_sections() -> None:
    _, _, _, config = _skeleton()
    modules = _section(config, "modules")
    assert [child.key for child in modules.children] == ["modules/src"]
    assert set(modules.children[0].pages) == {"module/src/a", "module/src/b"}
    assert modules.children[0].pages[0] == "module/src/b"  # 高重要性在前


def test_skeleton_importance_and_related_pages() -> None:
    _, _, _, config = _skeleton()
    assert config.page("home").importance == "high"  # type: ignore[union-attr]
    assert config.page("interface/src/a").importance == "low"  # type: ignore[union-attr]
    assert "module/src/a" in config.page("architecture").related_pages  # type: ignore[union-attr]
    assert "architecture" in config.page("module/src/a").related_pages  # type: ignore[union-attr]


# ---------------------------------------------------------------- 三向合并


def test_merge_human_nodes_kept_verbatim() -> None:
    _, _, _, skeleton = _skeleton()
    human = WikiPlanConfig(
        pages=[WikiPlanPage(page="module/src/a", goal="人工目标", importance="high")],
        sections=[
            WikiSection(
                key="root",
                title="我的目录",
                children=[WikiSection(key="start", title="起步", pages=["home", "overview"])],
            )
        ],
    )
    merged = merge(skeleton, WikiPlanConfig(), human)
    assert merged.sections is not None
    assert merged.sections[0].title == "我的目录"
    assert _section(merged, "start").title == "起步"
    assert _section(merged, "start").pages == ["home", "overview"]
    assert merged.page("module/src/a").goal == "人工目标"  # type: ignore[union-attr]


def test_merge_human_page_assignment_wins() -> None:
    _, _, _, skeleton = _skeleton()
    human = WikiPlanConfig(
        sections=[
            WikiSection(
                key="root",
                title="目录",
                children=[WikiSection(key="mine", title="我的", pages=["architecture"])],
            )
        ]
    )
    merged = merge(skeleton, WikiPlanConfig(), human)
    assert _section(merged, "mine").pages == ["architecture"]
    assert "architecture" not in _section(merged, "architecture").pages


def test_merge_custom_section_appended() -> None:
    _, _, _, skeleton = _skeleton()
    human = WikiPlanConfig(
        sections=[
            WikiSection(
                key="root",
                title="目录",
                children=[WikiSection(key="custom", title="自定义", pages=["overview"])],
            )
        ]
    )
    merged = merge(skeleton, WikiPlanConfig(), human)
    root = merged.sections[0]
    assert root.children[0].key == "custom"
    assert "architecture" in {child.key for child in root.children}


def test_merge_human_unsectioned_wins() -> None:
    facts, plan, module_map, skeleton = _skeleton()
    human = WikiPlanConfig(unsectioned=["interface/src/a"])
    merged = merge(skeleton, WikiPlanConfig(), human)
    assert "interface/src/a" in merged.unsectioned
    assert not _contains(merged, "interface/src/a")
    report = StructureVerifier(plan, facts, module_map).verify(merged)
    assert report.status == "passed", [issue.message for issue in report.issues]


def test_merge_completes_missing_page_specs() -> None:
    _, _, _, skeleton = _skeleton()
    draft = WikiPlanConfig(
        pages=[WikiPlanPage(page="module/src/a", goal="模型目标")],
        sections=None,
    )
    merged = merge(skeleton, draft, WikiPlanConfig())
    assert merged.page_ids == skeleton.page_ids
    assert merged.page("module/src/a").goal == "模型目标"  # type: ignore[union-attr]
    assert merged.page("module/src/b").goal != ""  # type: ignore[union-attr]


def test_order_plan_by_structure() -> None:
    _, plan, _, config = _skeleton()
    ordered = order_plan_by_structure(plan, config)
    page_ids = [task.page_id for task in ordered.tasks]
    assert page_ids[0] == "home"
    assert page_ids.index("home") < page_ids.index("module/src/a")
    assert set(page_ids) == {task.page_id for task in plan.tasks}


def _contains(config: WikiPlanConfig, page_id: str) -> bool:
    return any(page_id in section.pages for section in _walk(config.sections))


def _walk(sections: list[WikiSection] | None) -> list[WikiSection]:
    nodes: list[WikiSection] = []

    def visit(node: WikiSection) -> None:
        nodes.append(node)
        for child in node.children:
            visit(child)

    for section in sections or []:
        visit(section)
    return nodes


# ---------------------------------------------------------------- 四条校验


def test_structure_verify_passes_skeleton() -> None:
    facts, plan, module_map, config = _skeleton()
    report = StructureVerifier(plan, facts, module_map).verify(config)
    assert report.passed
    assert report.structure_sha256 == structure_sha256(config)


def test_structure_page_exists_rule() -> None:
    facts, plan, module_map, skeleton = _skeleton()
    human = WikiPlanConfig(
        sections=[
            WikiSection(
                key="root",
                title="目录",
                children=[WikiSection(key="ghost", title="幽灵", pages=["module/ghost"])],
            )
        ]
    )
    merged = merge(skeleton, WikiPlanConfig(), human)
    report = StructureVerifier(plan, facts, module_map).verify(merged)
    rules = {issue.rule for issue in report.issues}
    assert "structure_page_exists" in rules


def test_structure_full_coverage_rule() -> None:
    facts, plan, module_map, _ = _skeleton()
    report = StructureVerifier(plan, facts, module_map).verify(WikiPlanConfig())
    assert any(issue.rule == "structure_full_coverage" for issue in report.issues)


def test_structure_scope_resolvable_rule() -> None:
    facts = _facts()
    module_map = build_module_map(facts)
    plan = CoveragePlan(
        repo_id="r",
        snapshot_id="r@rev1",
        tasks=[
            PageTask(
                task_id="module/ghost",
                page_id="module/ghost",
                page_type=PageType.MODULE,
                scope="ghost",
            )
        ],
    )
    config = WikiPlanConfig(
        pages=[WikiPlanPage(page="module/ghost")],
        sections=[WikiSection(key="root", title="r", pages=["module/ghost"])],
    )
    report = StructureVerifier(plan, facts, module_map).verify(config)
    rules = {issue.rule for issue in report.issues}
    assert "structure_scope_resolvable" in rules


def test_structure_tree_acyclic_rule() -> None:
    facts, plan, module_map, _ = _skeleton()
    config = WikiPlanConfig.model_construct(
        pages=[],
        sections=[
            WikiSection.model_construct(key="root", title="r", children=[], pages=["home", "home"])
        ],
        unsectioned=[],
        notes=[],
        template="",
        languages=["zh"],
        full_bilingual=False,
    )
    rules = {
        issue.rule for issue in StructureVerifier(plan, facts, module_map).verify(config).issues
    }
    assert "structure_tree_acyclic" in rules


# ---------------------------------------------------------------- 图谱与导航


def _page(page_id: str, page_type: PageType, body: str) -> Page:
    return Page(
        meta=PageMeta(id=page_id, type=page_type, title=page_id, snapshot="r@rev1"),
        body=body,
    )


def test_graph_links_in_and_out() -> None:
    _, _, module_map, _ = _skeleton()
    pages = [
        _page("overview", PageType.OVERVIEW, "见 [A](module/src/a) 与 [B](module/src/b)。"),
        _page("module/src/a", PageType.MODULE, "回到 [总览](overview)。"),
        _page("module/src/b", PageType.MODULE, "没有链接。"),
    ]
    graph = WikiGraphBuilder().build(pages, module_map)
    assert graph.pages["overview"].links_out == ["module/src/a", "module/src/b"]
    assert graph.pages["module/src/a"].links_in == ["overview"]
    assert graph.pages["module/src/a"].links_out == ["overview"]
    assert graph.pages["overview"].kind == "overview"
    assert graph.modules["src/a"].deps == ["src/b"]


def test_graph_includes_structure_related_edges() -> None:
    _, _, module_map, _ = _skeleton()
    pages = [
        _page("overview", PageType.OVERVIEW, "无正文链接。"),
        _page("module/src/a", PageType.MODULE, "无正文链接。"),
    ]
    graph = WikiGraphBuilder().build(
        pages,
        module_map,
        {"overview": ["module/src/a"], "module/src/a": ["overview"]},
    )
    assert graph.pages["overview"].links_out == ["module/src/a"]
    assert graph.pages["module/src/a"].links_out == ["overview"]
    assert graph.pages["module/src/a"].links_in == ["overview"]


def test_graph_ignores_unknown_links() -> None:
    _, _, module_map, _ = _skeleton()
    graph = WikiGraphBuilder().build(
        [_page("overview", PageType.OVERVIEW, "[幽灵](module/ghost)")], module_map
    )
    assert graph.pages["overview"].links_out == []


def test_graph_gate_blocks_outside_link() -> None:
    graph = WikiGraph(pages={"module/a": WikiPageLinks(links_out=["module/ghost"], kind="module")})
    errors = check_graph_gate(graph, {"module/a"})
    assert errors and "越界" in errors[0]


def test_navigation_map() -> None:
    config = WikiPlanConfig(
        pages=[
            WikiPlanPage(page="home", importance="high", related_pages=["overview"]),
            WikiPlanPage(page="overview"),
        ]
    )
    nav = navigation_map(config)
    assert nav["home"].importance == "high"
    assert nav["home"].related_pages == ("overview",)
    assert nav["overview"].importance == "medium"


# ---------------------------------------------------------------- 存储与门禁


def _meta(page_id: str) -> TaskMeta:
    return TaskMeta(
        task_id="t",
        page_id=page_id,
        page_type=PageType.MODULE,
        title_hint=page_id,
        repo_id="r",
        snapshot_id="r@rev1",
        prompt_version="module_page@1",
    )


def _stage_page(store: FilesystemPageStore, page_id: str, body: str) -> None:
    text = f"---\nid: {page_id}\ntype: module\ntitle: {page_id}\nsnapshot: r@rev1\n---\n{body}\n"
    result_text = PageResult(page_id=page_id, snapshot="r@rev1").model_dump_json(indent=2)
    report = VerifyReport(
        page_id=page_id,
        status="passed",
        verifier_version="verify-v1",
        page_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        result_sha256=hashlib.sha256(result_text.encode("utf-8")).hexdigest(),
    )
    store.stage(
        text,
        result_text,
        report,
        _meta(page_id),
        PageDeps(page_id=page_id, snapshot_id="r@rev1"),
    )


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FilesystemPageStore:
    monkeypatch.setenv("CODINGWIKI_HOME", str(tmp_path / ".codingwiki"))
    return FilesystemPageStore("r")


def _module_plan() -> CoveragePlan:
    return CoveragePlan(
        repo_id="r",
        snapshot_id="r@rev1",
        tasks=[
            PageTask(
                task_id="module/src/a",
                page_id="module/src/a",
                page_type=PageType.MODULE,
                title_hint="A",
                scope="src/a",
            ),
            PageTask(
                task_id="module/src/b",
                page_id="module/src/b",
                page_type=PageType.MODULE,
                title_hint="B",
                scope="src/b",
            ),
        ],
    )


def test_publish_writes_structure_and_graph(store: FilesystemPageStore) -> None:
    facts = _facts()
    module_map = build_module_map(facts)
    plan = _module_plan()
    config = StructurePlanner().skeleton(plan, module_map, facts)
    report = StructureVerifier(plan, facts, module_map).verify(config)
    assert report.passed
    store.stage_structure(config, report)
    assert store.load_structure_draft() is not None
    _stage_page(store, "module/src/a", "见 [B](module/src/b)。")
    _stage_page(store, "module/src/b", "回到 [A](module/src/a)。")
    index = store.publish("r@rev1", module_map=module_map)
    version_dir = store.version_dir(index.version_id)
    assert (version_dir / "structure.json").is_file()
    assert (version_dir / "graph.json").is_file()
    graph = WikiGraph.model_validate_json((version_dir / "graph.json").read_text(encoding="utf-8"))
    assert graph.pages["module/src/a"].links_out == ["module/src/b"]
    assert graph.pages["module/src/b"].links_in == ["module/src/a"]


def test_publish_rejects_structure_hash_mismatch(store: FilesystemPageStore) -> None:
    facts = _facts()
    module_map = build_module_map(facts)
    plan = _module_plan()
    config = StructurePlanner().skeleton(plan, module_map, facts)
    report = StructureVerifier(plan, facts, module_map).verify(config)
    store.stage_structure(config, report)
    _stage_page(store, "module/src/a", "正文。")
    _stage_page(store, "module/src/b", "正文。")
    path = store.root / "drafts" / "structure.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["notes"] = [*data.get("notes", []), "篡改"]
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(InputError, match="通过校验后被修改"):
        store.publish("r@rev1", module_map=module_map)


def test_publish_rejects_structure_page_not_published(store: FilesystemPageStore) -> None:
    facts = _facts()
    module_map = build_module_map(facts)
    plan = CoveragePlan(
        repo_id="r",
        snapshot_id="r@rev1",
        tasks=[
            PageTask(task_id="home", page_id="home", page_type=PageType.HOME, title_hint="首页"),
            PageTask(
                task_id="module/src/a",
                page_id="module/src/a",
                page_type=PageType.MODULE,
                scope="src/a",
            ),
        ],
    )
    config = StructurePlanner().skeleton(plan, module_map, facts)
    report = StructureVerifier(plan, facts, module_map).verify(config)
    assert report.passed
    store.stage_structure(config, report)
    _stage_page(store, "module/src/a", "正文。")
    with pytest.raises(InputError, match="结构树引用了不在本次发布中的页面"):
        store.publish("r@rev1", module_map=module_map)
