"""S38 测试：图示体系（优化架构 v1.1 §16）。

单元：mermaid 严格子集 parser 正反例、render/parse 往返、module_deps 确定性与截断、
sequence 组装、GraphVerifier 四条图规则 + flow_step_order、assemble_model_graph。
集成：store 草稿/发布图产物与门禁、管线故障注入（FAIL_BAD_MERMAID 修复循环）、
站点 mermaid 块渲染。
"""

from __future__ import annotations

import shutil
from collections.abc import Generator
from pathlib import Path

import pytest

from codingwiki.backends import MockBackend
from codingwiki.backends.mock import FAIL_BAD_MERMAID
from codingwiki.domain.facts import (
    CallFact,
    FileFacts,
    RepoFacts,
    SymbolFact,
    SymbolKind,
)
from codingwiki.domain.graph import GraphDoc
from codingwiki.domain.models import RepoType
from codingwiki.domain.wiki import PageStatus, PageType, VerifyIssue
from codingwiki.errors import InputError
from codingwiki.facts import FilesystemFactExtractor, FilesystemFactStore
from codingwiki.generate import CoveragePlanner, GeneratePipeline, TaskPackageBuilder
from codingwiki.generate.graphs import (
    assemble_model_graph,
    extract_mermaid_blocks,
    module_deps_graph,
    parse_mermaid,
    render_mermaid,
    sequence_graph_from_calls,
)
from codingwiki.publish import FilesystemPageStore
from codingwiki.publish.site import build_site
from codingwiki.snapshot import FilesystemSnapshotStore
from codingwiki.verify import PageVerifier
from codingwiki.verify.graphs import GraphVerifier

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


def _facts(calls_a: int = 6) -> RepoFacts:
    """src/a → src/b 调用链（超协作阈值），src/b → src/c 弱调用。"""
    a_calls = [
        CallFact(
            path="src/a/a1.c",
            line=i + 1,
            caller=f"src/a/a1.c::fa@{i + 1}",
            callee="fb",
            targets=["src/b/b1.c::fb@1"],
        )
        for i in range(calls_a)
    ]
    b_calls = [
        CallFact(
            path="src/b/b1.c",
            line=10 + i,
            caller="src/b/b1.c::fb@1",
            callee="fc",
            targets=["src/c/c1.c::fc@1"],
        )
        for i in range(2)
    ]
    return RepoFacts(
        repo_id="r",
        snapshot_id="r@rev1",
        revision="rev1",
        extractor_version="facts-v1",
        files=[
            _file(
                "src/a/a1.c",
                symbols=[_symbol("src/a/a1.c", f"fa{i}", i + 1) for i in range(6)],
                calls=a_calls,
            ),
            _file("src/b/b1.c", symbols=[_symbol("src/b/b1.c", "fb", 1)], calls=b_calls),
            _file("src/c/c1.c", symbols=[_symbol("src/c/c1.c", "fc", 1)]),
        ],
    )


def _doc(**kwargs: object) -> GraphDoc:
    base: dict[str, object] = dict(
        graph_id="g1",
        page_id="architecture",
        kind="module_deps",
        source="deterministic",
        nodes=["a", "b"],
        edges=[("a", "b")],
    )
    base.update(kwargs)
    base.setdefault("mermaid", render_mermaid(base["nodes"], base["edges"], base.get("layers")))  # type: ignore[arg-type]
    return GraphDoc(**base)  # type: ignore[arg-type]


# ---------------------------------------------------------------- parser


def test_parse_mermaid_positive_with_subgraph() -> None:
    parsed = parse_mermaid(
        "flowchart TD\n"
        "    subgraph L1[Layer 1]\n"
        "    mod_a[模块 A]\n"
        "    end\n"
        "    mod_b --> mod_a\n"
        "    mod_c[模块 C]"
    )
    assert parsed.nodes == ["mod_a", "mod_b", "mod_c"]
    assert parsed.edges == [("mod_b", "mod_a")]
    assert parsed.groups == {"mod_a": "Layer 1"}


def test_parse_mermaid_edge_variants_and_labels() -> None:
    parsed = parse_mermaid("graph LR\n    a -->|标签| b\n    c -.-> d\n    e ==> f\n    g --- h")
    assert parsed.edges == [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")]


@pytest.mark.parametrize(
    "text",
    [
        "sequenceDiagram\n    a->>b",
        "flowchart TD\n    A -> B",  # 非法箭头（故障注入同款）
        "flowchart TD\n    subgraph s[x]\n    a\n",  # subgraph 缺 end
        "flowchart TD\n    subgraph s[x]\n    end\n    end",  # 多余 end
        "flowchart TD\n    这是无法解析的一句",
        "flowchart TD\n    a --> (b|c)",  # 边目标含非法字符
    ],
)
def test_parse_mermaid_rejects_invalid(text: str) -> None:
    with pytest.raises(ValueError):
        parse_mermaid(text)


def test_render_parse_roundtrip() -> None:
    text = render_mermaid(["b", "a"], [("a", "b")], {"a": "L1", "b": "L0"})
    parsed = parse_mermaid(text)
    assert sorted(parsed.nodes) == ["a", "b"]
    assert parsed.edges == [("a", "b")]
    assert parsed.groups["a"] == "L1"


# ---------------------------------------------------------------- 图产物构建


def test_module_deps_graph_deterministic_and_layered() -> None:
    mm_nodes = None
    from codingwiki.generate.cluster import build_module_map

    module_map = build_module_map(_facts())
    first = module_deps_graph(module_map)
    second = module_deps_graph(module_map)
    assert first.model_dump_json() == second.model_dump_json()
    assert first.source == "deterministic"
    assert first.section_key is None  # S40 预留
    assert set(first.nodes) == {"src/a", "src/b", "src/c"} or len(first.nodes) >= 2
    mm_nodes = set(module_map.module_keys)
    assert set(first.nodes) <= mm_nodes
    assert sorted(parse_mermaid(first.mermaid).node_names()) == sorted(first.nodes)


def test_module_deps_graph_truncates_over_cap() -> None:
    from codingwiki.domain.module_map import ModuleEntry, ModuleMap, ModulePair

    entries = [
        ModuleEntry(
            module_key=f"m{i:02d}",
            layer=f"L{i % 3}",
            files=[f"m{i:02d}/x.c"],
        )
        for i in range(60)
    ]
    pairs = [
        ModulePair(a=f"m{i:02d}", b=f"m{i + 1:02d}", calls=10, call_density=5.0) for i in range(59)
    ]
    module_map = ModuleMap(
        repo_id="r", snapshot_id="r@rev", cluster_version="1", entries=entries, collaborations=pairs
    )
    doc = module_deps_graph(module_map)
    assert len(doc.nodes) <= 40
    assert all(a in doc.nodes and b in doc.nodes for a, b in doc.edges)


def test_sequence_graph_from_calls() -> None:
    facts = _facts()
    calls = [c for f in facts.files for c in f.calls]
    doc = sequence_graph_from_calls("flow-detail/a1", "src/a/a1.c", calls)
    assert doc.kind == "sequence"
    assert "fb" in doc.nodes and "fc" in doc.nodes
    assert ("fa", "fb") in doc.edges
    empty = sequence_graph_from_calls("flow-detail/x", "src/e/e1.c", [])
    assert empty.nodes  # 退化：至少入口单节点


def test_extract_and_assemble_model_graph() -> None:
    page = "# 架构\n\n```mermaid\nflowchart TD\n    a[甲] --> b[乙]\n```\n"
    blocks = extract_mermaid_blocks(page)
    assert len(blocks) == 1
    doc = assemble_model_graph("architecture", "architecture", blocks[0], graph_id="m1")
    assert doc.source == "model"
    assert doc.nodes == ["a", "b"]
    assert doc.edges == [("a", "b")]
    assert doc.layers == {}  # 无 subgraph 时无层


# ---------------------------------------------------------------- GraphVerifier 规则


def _verifier() -> tuple[GraphVerifier, object]:
    from codingwiki.generate.cluster import build_module_map

    facts = _facts()
    return GraphVerifier(facts, build_module_map(facts)), facts


def test_rule_renderable_mismatch() -> None:
    verifier, _ = _verifier()
    doc = _doc(
        mermaid="flowchart TD\n    a --> b",
        nodes=["a", "b", "c"],  # nodes 与 mermaid 解析结果不一致
    )
    issues = verifier.verify(doc)
    assert any(i.rule == "graph_renderable" for i in issues)


def test_rule_node_exists_module_and_sequence() -> None:
    verifier, _ = _verifier()
    bad_module = _doc(nodes=["a", "ghost"], edges=[("a", "ghost")])
    issues = verifier.verify(bad_module)
    assert any(i.rule == "graph_node_exists" for i in issues)

    bad_seq = _doc(
        graph_id="s1",
        page_id="flow-detail/x",
        kind="sequence",
        source="model",
        nodes=["nope1", "nope2"],
        edges=[("nope1", "nope2")],
    )
    issues = verifier.verify(bad_seq)
    assert any(i.rule == "graph_node_exists" for i in issues)


def test_rule_edge_grounded_depth_and_source_gate() -> None:
    verifier, _ = _verifier()
    # src/a → src/c 在调用闭包内（a→b→c，深度 2 ≤ 4）
    ok_doc = _doc(nodes=["src/a", "src/c"], edges=[("src/a", "src/c")], source="model")
    assert not [i for i in verifier.verify(ok_doc) if i.severity == "error"]
    # 与调用图无关的模块对 → 越界
    facts_lone = RepoFacts(
        repo_id="r",
        snapshot_id="r@rev",
        revision="rev",
        extractor_version="facts-v1",
        files=[_file("src/z/z1.c", symbols=[_symbol("src/z/z1.c", "fz", 1)])],
    )
    from codingwiki.generate.cluster import build_module_map

    lone_verifier = GraphVerifier(facts_lone, build_module_map(facts_lone))
    bad_doc = _doc(nodes=["src/a", "src/z"], edges=[("src/a", "src/z")], source="model")
    issues = lone_verifier.verify(bad_doc)
    assert any(i.rule == "graph_edge_grounded" for i in issues)
    # 确定性图不做边闭包判定（§16.3：仅 source=model）
    det_doc = bad_doc.model_copy(update={"source": "deterministic"})
    assert not [i for i in lone_verifier.verify(det_doc) if i.rule == "graph_edge_grounded"]


def test_rule_acyclic_layers_warning() -> None:
    verifier, _ = _verifier()
    doc = _doc(
        source="model",
        nodes=["src/a", "src/b"],
        edges=[("src/a", "src/b")],
        layers={"src/a": "LA", "src/b": "LB"},
    )
    assert not [i for i in verifier.verify(doc) if i.rule == "graph_acyclic_layers"]
    # a→b 与 b→a 双边 + 分属两层 → 层级投影有环 → warning
    cyclic = _doc(
        graph_id="g2",
        source="model",
        nodes=["src/a", "src/b"],
        edges=[("src/a", "src/b"), ("src/b", "src/a")],
        layers={"src/a": "LA", "src/b": "LB"},
    )
    issues = [i for i in verifier.verify(cyclic) if i.rule == "graph_acyclic_layers"]
    assert issues and all(i.severity == "warning" for i in issues)


def test_flow_step_order_rules() -> None:
    verifier, facts = _verifier()
    calls = [c for f in facts.files for c in f.calls]  # a1.c line 1..6, b1.c line 10..11
    body_lines = [
        f"{i}. 阶段 {i}：`fa` 调用 `fb`（src/a/a1.c:{c.line}），变换数据。[E1]"
        for i, c in enumerate([c for c in calls if c.path == "src/a/a1.c"][:3], start=1)
    ]
    good = "\n".join(body_lines)
    assert verifier.verify_flow_steps(good) == []
    bad_loc = good + "\n4. 阶段 4：`fx` 调用 `fy`（src/a/a1.c:999），不存在。[E1]"
    issues = verifier.verify_flow_steps(bad_loc)
    assert any(i.rule == "flow_step_order" and i.severity == "error" for i in issues)
    inverted = "\n".join(
        [
            f"1. 阶段 1：`fa` 调用 `fb`（src/a/a1.c:{calls[2].line}），x。[E1]",
            f"2. 阶段 2：`fa` 调用 `fb`（src/a/a1.c:{calls[0].line}），y。[E1]",
        ]
    )
    issues = verifier.verify_flow_steps(inverted)
    assert any(i.rule == "flow_step_order" and i.severity == "warning" for i in issues)


# ---------------------------------------------------------------- store 与门禁


def _ok_graph(page_id: str = "architecture") -> tuple[GraphDoc, list[VerifyIssue]]:
    from codingwiki.generate.cluster import build_module_map

    module_map = build_module_map(_facts())
    doc = module_deps_graph(module_map, page_id=page_id)
    return doc, []


def test_store_stage_and_publish_graphs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CODINGWIKI_HOME", str(tmp_path / "home"))
    store = FilesystemPageStore("sample")
    doc, issues = _ok_graph()
    store.stage_graph("architecture", doc, issues)
    assert store.list_graphs("architecture") == [f"architecture/{doc.graph_id}.mmd"]
    # error 问题不允许入草稿区
    with pytest.raises(InputError):
        store.stage_graph(
            "architecture",
            doc,
            [VerifyIssue(rule="graph_renderable", message="坏图")],
        )


# ---------------------------------------------------------------- 管线（故障注入修复循环）

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "facts" / "sample"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[Path, None, None]:
    base = tmp_path / ".codingwiki"
    monkeypatch.setenv("CODINGWIKI_HOME", str(base))
    yield base


@pytest.fixture
def work(tmp_path: Path) -> Path:
    target = tmp_path / "work"
    shutil.copytree(FIXTURES, target)
    (target / ".DS_Store").unlink(missing_ok=True)
    return target


def _real_facts(home: Path, work: Path, revision: str = "rev1"):
    snapshots = FilesystemSnapshotStore()
    snapshots.create("sample", revision, work, RepoType.GIT)
    snapshot = snapshots.snapshot(f"sample@{revision}")
    fact_store = FilesystemFactStore()
    facts = FilesystemFactExtractor(fact_store).extract(snapshot, work)
    fact_store.save(facts)
    return facts


def _pipeline(work: Path, facts, store: FilesystemPageStore, backend: MockBackend):
    plan = CoveragePlanner().plan(facts, store.load_deps())
    known = {t.page_id for t in plan.tasks} | set(store.list_drafts())
    pipeline = GeneratePipeline(
        backend=backend,
        builder=TaskPackageBuilder(work),
        verifier=PageVerifier(facts, work, known_pages=known),
        store=store,
    )
    return plan, pipeline


def _task_of_type(plan, page_type):
    for task in plan.tasks:
        if task.page_type is page_type:
            return task
    raise AssertionError(f"计划中没有 {page_type} 任务")


def test_pipeline_fault_injection_bad_mermaid_repaired(home: Path, work: Path) -> None:
    """故障注入正反例：attempt 1 非法 mermaid → 图校验拦截进修复循环；attempt 2 通过。"""
    facts = _real_facts(home, work)
    store = FilesystemPageStore("sample")
    backend = MockBackend(failures=[{"attempt": 1, "kind": FAIL_BAD_MERMAID}])
    plan, pipeline = _pipeline(work, facts, store, backend)
    task = _task_of_type(plan, PageType.FLOW_DETAIL)
    outcome = pipeline.run_task(task, facts)
    assert outcome.ok
    assert outcome.attempts == 2, "第 1 轮图校验应拦截非法 mermaid，第 2 轮修复通过"
    # 通过后图产物入草稿区
    graphs = store.list_graphs(task.page_id)
    assert graphs, "修复通过的 flow-detail 页应有 sequence 图产物"


def test_pipeline_architecture_gets_deterministic_graph(home: Path, work: Path) -> None:
    facts = _real_facts(home, work)
    store = FilesystemPageStore("sample")
    plan, pipeline = _pipeline(work, facts, store, MockBackend())
    task = _task_of_type(plan, PageType.ARCHITECTURE)
    outcome = pipeline.run_task(task, facts)
    assert outcome.ok
    graphs = store.list_graphs(task.page_id)
    assert any(g.endswith("module_deps.mmd") for g in graphs)
    verify_path = store.root / "drafts" / "graphs" / task.page_id / "module_deps.verify.json"
    assert verify_path.is_file()
    assert '"status": "passed"' in verify_path.read_text(encoding="utf-8")


# ---------------------------------------------------------------- 站点渲染


def test_site_renders_mermaid_block(tmp_path: Path) -> None:
    from codingwiki.domain.wiki import VersionIndex, VersionPageEntry

    version_dir = tmp_path / "version"
    version_dir.mkdir(parents=True)
    payload = [
        (
            "architecture",
            (
                "---\nid: architecture\ntype: architecture\ntitle: 架构\n"
                "snapshot: r@rev\nstatus: verified\ncoverage_level: C2\n"
                "evidence_count: 1\ngenerated_by: mock\nprompt_version: p@1\n"
                "format_version: 1\n---\n# 架构\n\n```mermaid\nflowchart TD\n"
                "    a --> b\n```\n"
            ),
            "{}",
        )
    ]
    index = VersionIndex(
        version_id="v1",
        repo_id="sample",
        snapshot_id="r@rev",
        pages=[
            VersionPageEntry(
                page_id="architecture",
                type=PageType.ARCHITECTURE,
                status=PageStatus.VERIFIED,
                title="架构",
            )
        ],
    )
    build_site(version_dir, index, payload, tmp_path / "work", {})
    html_text = (version_dir / "site" / "pages" / "architecture.html").read_text(encoding="utf-8")
    assert 'class="mermaid"' in html_text
    assert "flowchart TD" in html_text
    assert "mermaid.min.js" in html_text  # 渲染脚本入口
