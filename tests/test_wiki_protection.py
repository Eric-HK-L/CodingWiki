"""S39 人工干预保护 + 证据级增量（优化架构 v1.1 §17.11 验收判据 1、2、6）。

三层：
- 单元（纯文本 / 确定性）：章节切分、三向合并、变更分级、证据重绑定、校验规则正反例；
- 集成（进程内管线 + mock）：人工段存活、rewritten 不走模型、伪造 protection 进修复循环；
- 端到端（真实 CLI）：edit / sync-back 的落盘、校验拒绝与退出码。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from codingwiki.backends import MockBackend
from codingwiki.backends.mock import FAIL_FAKE_PROTECTION
from codingwiki.backends.protocol import BackendResult, TaskPacket
from codingwiki.domain.facts import RepoFacts
from codingwiki.domain.front_matter import dump_front_matter, parse_front_matter
from codingwiki.domain.models import RepoType
from codingwiki.domain.sections import (
    STALE_MARKER,
    UNMERGED_MARKER,
    Section,
    find_section,
    human_hash,
    join_sections,
    normalize_title,
    split_sections,
)
from codingwiki.domain.wiki import (
    Evidence,
    Page,
    PageDeps,
    PageMeta,
    PageProtection,
    PageResult,
    PageType,
    TaskMeta,
    VerifyReport,
)
from codingwiki.errors import InputError
from codingwiki.facts import FilesystemFactExtractor, FilesystemFactStore
from codingwiki.generate import CoveragePlanner, GeneratePipeline, TaskPackageBuilder
from codingwiki.generate.incremental import (
    GRADE_HIGH,
    GRADE_LOW,
    GRADE_MEDIUM,
    EvidenceRebinder,
    changed_files,
    evidence_refs,
    grade_change,
)
from codingwiki.generate.pipeline import _enforce_strict
from codingwiki.publish import FilesystemPageStore
from codingwiki.publish.edit import MODE_REWRITE, MODE_SUPPLEMENT, apply_edit
from codingwiki.publish.merge import PageMerger, dump_page, load_page, refresh_snapshot
from codingwiki.snapshot import FilesystemSnapshotStore
from codingwiki.verify import PageVerifier
from codingwiki.verify.verifier import STRICT_AT_GENERATION

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "facts" / "sample"
PAGE = "module/src"
HUMAN_TITLE = "运维备注"
# 人工段：含模糊词「大概」与一个证据引用——人工内容不受机器内容规则约束
NOTE = "发布前先核对 `helper` 的返回值约定：这个函数大概只做加一。调用方见对外入口表。"
NOTE_CITED = f"{NOTE}入口签名见 [E1]。"
HELPER = "src/helper.c"


# ---------------------------------------------------------------- 工具


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    base = tmp_path / ".codingwiki"
    monkeypatch.setenv("CODINGWIKI_HOME", str(base))
    return base


@pytest.fixture
def work(tmp_path: Path) -> Path:
    target = tmp_path / "work"
    shutil.copytree(FIXTURES, target)
    (target / ".DS_Store").unlink(missing_ok=True)
    return target


def _facts(work: Path, revision: str) -> RepoFacts:
    snapshots = FilesystemSnapshotStore()
    snapshots.create("sample", revision, work, RepoType.GIT)
    snapshot = snapshots.snapshot(f"sample@{revision}")
    fact_store = FilesystemFactStore()
    facts = FilesystemFactExtractor(fact_store).extract(snapshot, work)
    fact_store.save(facts)
    return facts


def _loader(*versions: RepoFacts) -> Callable[[str], RepoFacts | None]:
    table = {item.revision: item for item in versions}
    return table.get


class CountingBackend:
    """包装 mock，记录被调用的 page_id。"""

    def __init__(self, inner: MockBackend | None = None) -> None:
        self.inner = inner or MockBackend()
        self.calls: list[str] = []

    def run(self, packet: TaskPacket) -> BackendResult:
        meta = json.loads((packet.workspace / "meta.json").read_text(encoding="utf-8"))
        self.calls.append(str(meta["page_id"]))
        return self.inner.run(packet)


def _pipeline(
    work: Path,
    facts: RepoFacts,
    store: FilesystemPageStore,
    backend: MockBackend | CountingBackend | None = None,
    loader: Callable[[str], RepoFacts | None] | None = None,
) -> tuple:
    plan = CoveragePlanner().plan(facts, store.load_deps(), None, old_facts_loader=loader)
    known = {t.page_id for t in plan.tasks} | set(store.list_drafts())
    pipeline = GeneratePipeline(
        backend=backend or MockBackend(),
        builder=TaskPackageBuilder(work),
        verifier=PageVerifier(facts, work, known_pages=known),
        store=store,
    )
    return plan, pipeline


def _rules(report: VerifyReport) -> list[str]:
    return sorted(i.rule for i in report.issues)


def _task_meta(snapshot: str = "r@1", evidence: Sequence[Evidence] = ()) -> TaskMeta:
    return TaskMeta(
        task_id="t",
        page_id=PAGE,
        page_type=PageType.MODULE,
        title_hint="src",
        repo_id="sample",
        snapshot_id=snapshot,
        prompt_version="p",
        evidence=list(evidence),
    )


def _page(body: str) -> Page:
    """手搭页面（front matter 最小字段），供纯文本规则测试。"""
    return Page(
        meta=PageMeta(id=PAGE, type=PageType.MODULE, title="src", snapshot="r@1"),
        body=body,
        result=PageResult(page_id=PAGE, snapshot="r@1"),
    )


def _body(pairs: Sequence[tuple[str, str]]) -> str:
    return "# 标题\n\n" + "\n".join(f"## {title}\n\n{content}" for title, content in pairs) + "\n"


def _protect(page: Page, sections: Sequence[str], mode: str = "supplemented") -> Page:
    norms = {normalize_title(title) for title in sections}
    if mode == "rewritten":
        digest = human_hash(s.text for s in split_sections(page.body) if s.title_norm != "出处")
        protection = PageProtection(mode="rewritten", human_sections=[], human_sha256=digest)
    else:
        digest = human_hash(
            s.text for s in split_sections(page.body) if s.title and s.title_norm in norms
        )
        protection = PageProtection(
            mode="supplemented", human_sections=list(sections), human_sha256=digest
        )
    return page.model_copy(update={"meta": page.meta.model_copy(update={"protection": protection})})


def _draft(store: FilesystemPageStore, page_id: str = PAGE) -> tuple[Page, TaskMeta, str, str]:
    loaded = store.load_draft(page_id)
    meta = store.draft_meta(page_id)
    assert loaded is not None and meta is not None
    return load_page(*loaded), meta, loaded[0], loaded[1]


def _rebody(page_text: str, body: str) -> str:
    meta, _old = parse_front_matter(page_text)
    return f"{dump_front_matter(meta)}\n{body}"


def _section_text(page: Page, title: str) -> str:
    section = find_section(split_sections(page.body), title)
    assert section is not None, f"页面缺少章节 {title}"
    return section.text


# ================================================================ 一、单元：章节与哈希


def test_sections_roundtrip_keeps_text_and_closing_hash() -> None:
    body = (
        "# 标题\n\n前言。\n\n## C#\n\n```c\n## 不是标题\n```\n\n### 三级\n内容  \n\n"
        "## 出处\n[E1]: a.py\n"
    )
    sections = split_sections(body)
    assert [s.title for s in sections] == ["", "C#", "出处"]
    assert normalize_title("职责 边界  ## ") == "职责 边界"
    assert find_section(sections, "c#") is None  # 不做大小写折叠
    assert find_section(sections, "C#") is sections[1]
    assert sections[1].text == "## C#\n\n```c\n## 不是标题\n```\n\n### 三级\n内容  "


def test_human_hash_masks_evidence_ids_but_not_other_text() -> None:
    assert human_hash(["## 备注\n见 [E3]"]) == human_hash(["## 备注\n见 [E12]  "])
    assert human_hash(["## 备注\n见 [E3]"]) != human_hash(["## 备注\n见 [E3]。"])


def test_refresh_snapshot_only_moves_metadata() -> None:
    page_text, result_text = dump_page(_page("正文 [E1]\n\n## 出处\n[E1]: a · 快照 r@1"))
    new_text, new_result = refresh_snapshot(page_text, result_text, "r@1", "r@2")
    page = load_page(new_text, new_result)
    assert page.meta.snapshot == "r@2"
    assert page.body == "正文 [E1]\n\n## 出处\n[E1]: a · 快照 r@2"
    assert PageResult.model_validate_json(new_result).snapshot == "r@2"


# ================================================================ 一、单元：三向合并


def test_merge_full_keeps_human_section_and_remaps_ids() -> None:
    old = _protect(
        _page(_body([("职责边界", "机器旧文 [E1]"), (HUMAN_TITLE, "人工 [E1]"), ("出处", "")])),
        [HUMAN_TITLE],
    )
    new = _page(_body([("职责边界", "机器新文 [E7]"), ("出处", "")]))
    merged = PageMerger().merge(old, new, rebind={"E1": "E7"}, full=True, affected=lambda _t: True)
    titles = [s.title for s in split_sections(merged.body)][1:]  # 首个是前言
    assert titles == ["职责边界", HUMAN_TITLE, "出处"]  # 人工段插回原相邻位置
    assert _section_text(merged, HUMAN_TITLE) == f"## {HUMAN_TITLE}\n\n人工 [E7]"
    assert merged.meta.protection is not None
    assert merged.meta.protection.mode == "supplemented"


def test_merge_partial_keeps_unaffected_machine_sections() -> None:
    old = _page(
        _body(
            [("职责边界", "旧 [E1]"), ("依赖与影响", "旧依赖 [E1]"), ("被删段", "z"), ("出处", "")]
        )
    )
    new = _page(
        _body(
            [
                ("职责边界", "新 [E1]"),
                ("依赖与影响", "新依赖 [E1]"),
                ("新增段", "x [E1]"),
                ("出处", ""),
            ]
        )
    )
    merged = PageMerger().merge(
        old, new, full=False, affected=lambda title: title == normalize_title("职责边界")
    )
    sections = {s.title: s.text for s in split_sections(merged.body)}
    assert sections["职责边界"] == "## 职责边界\n\n新 [E1]"  # 受影响：取新草稿
    assert sections["依赖与影响"] == "## 依赖与影响\n\n旧依赖 [E1]"  # 未受影响：保留旧文
    assert "被删段" not in sections  # 模型删改的章节：不携带
    assert "新增段" not in sections  # 最小影响：新草稿新增章节不携带


def test_merge_full_appends_human_as_unmerged_when_structure_changed() -> None:
    old = _protect(
        _page(_body([("职责边界", "a [E1]"), (HUMAN_TITLE, "人工 [E1]"), ("出处", "")])),
        [HUMAN_TITLE],
    )
    new = _page(_body([("完全不同的段", "b [E1]"), ("出处", "")]))
    merged = PageMerger().merge(old, new, full=True)
    sections = split_sections(merged.body)
    assert [s.title for s in sections][1:] == ["完全不同的段", HUMAN_TITLE, "出处"]
    human = find_section(sections, HUMAN_TITLE)
    assert human is not None and human.marker == UNMERGED_MARKER  # 宁多勿丢：追加页尾并标记


def test_rewrite_refresh_keeps_hash_and_marks_stale() -> None:
    old = _protect(
        _page(_body([("职责边界", "a [E1]"), ("出处", "[E1]: src/a.py · 快照 r@1")])),
        [],
        mode="rewritten",
    )
    refreshed = PageMerger().rewrite_refresh(old, rebind={"E1": None}, evidence={}, snapshot="r@2")
    section = find_section(split_sections(refreshed.body), "职责边界")
    assert section is not None and section.marker == STALE_MARKER
    assert refreshed.meta.protection is not None and old.meta.protection is not None
    assert refreshed.meta.protection.human_sha256 == old.meta.protection.human_sha256
    assert "已失效" in refreshed.body and "r@2" in refreshed.body


def test_rewrite_refresh_dedupes_many_to_one_rebind() -> None:
    """cuphy 实测回归：多条旧证据内容相同，全部映射到同一新编号时不能产生重复编号。"""
    e = lambda i, q="同一段": Evidence(id=f"E{i}", file="src/a.py", quote=q, line_hint=i)  # noqa: E731
    old = _page(
        _body([("职责边界", "a [E35] b [E39] c [E42]"), ("出处", "[E35]: a\n[E39]: a\n[E42]: a")])
    )
    old = _protect(
        old.model_copy(
            update={
                "result": PageResult(
                    page_id=PAGE,
                    snapshot="r@1",
                    evidence=[e(35), e(39), e(42)],
                )
            }
        ),
        [],
        mode="rewritten",
    )
    refreshed = PageMerger().rewrite_refresh(
        old, rebind={"E35": "E7", "E39": "E7", "E42": "E7"}, evidence={"E7": e(7)}, snapshot="r@2"
    )
    assert refreshed.result is not None
    assert [item.id for item in refreshed.result.evidence] == ["E7"]  # 不再是 evidence id 重复
    assert _section_text(refreshed, "职责边界") == "## 职责边界\n\na [E7] b [E7] c [E7]"
    assert _section_text(refreshed, "出处").count("[E7]:") == 1  # 出处段同一编号只留一行
    assert refreshed.meta.protection is not None and old.meta.protection is not None
    assert refreshed.meta.protection.human_sha256 == old.meta.protection.human_sha256


def test_rewrite_and_supplement_reject_illegal_input() -> None:
    page = _page(_body([("职责边界", "a [E1]"), ("出处", "")]))
    with pytest.raises(InputError, match="只能包含一个二级章节"):
        PageMerger().supplement(page, "甲", "## 甲\n\nx\n\n## 乙\n\ny")
    with pytest.raises(InputError, match="出处"):
        PageMerger().supplement(page, "出处", "x")
    with pytest.raises(InputError, match="系统标记"):
        PageMerger().rewrite(page, f"## 甲\n\nx\n\n{STALE_MARKER}\n## 乙\n\ny")
    with pytest.raises(InputError, match="出处段必须是最后一节"):
        PageMerger().rewrite(page, _body([("职责边界", "a [E1]"), ("出处", ""), ("附录", "x")]))
    rewritten = PageMerger().rewrite(page, page.body)
    with pytest.raises(InputError, match="rewritten"):
        PageMerger().supplement(rewritten, "备注", "x")


def test_sync_back_absorbs_only_changed_sections() -> None:
    page = _page(_body([("职责边界", "机器"), (HUMAN_TITLE, "人工原文"), ("出处", "")]))
    baseline = "# 标题\n\n## 职责边界\n\n机器\n\n## 运维备注\n\n人工原文\n\n## 参考源码\n\n旧\n"
    external = (
        "# 标题\n\n## 职责边界\n\n机器\n\n## 运维备注\n\n人工改动 [模块](Module-src)\n\n"
        "## 发布检查单\n\n- 跑全量测试\n\n## 参考源码\n\n外部乱改\n"
    )
    report = PageMerger().sync_back(
        page, external, baseline_md=baseline, link_names={"Module-src": PAGE}
    )
    assert report.absorbed == [HUMAN_TITLE, "发布检查单"]
    assert report.ignored == ["参考源码"]  # 系统章节不吸收
    assert report.page.meta.protection is not None
    assert report.page.meta.protection.human_sections == [HUMAN_TITLE, "发布检查单"]
    assert "](module/src)" in report.page.body  # 导出链接还原为 page_id
    assert "外部乱改" not in report.page.body


# ================================================================ 一、单元：分级与重绑定


def test_grade_change_is_deterministic(work: Path) -> None:
    """low ← 注释；high ← 公开符号签名变化；medium ← 新增公开符号。"""
    v1 = _facts(work, "rev1")
    helper = work / HELPER
    helper.write_text(helper.read_text(encoding="utf-8") + "\n// 只是注释\n", encoding="utf-8")
    v2 = _facts(work, "rev2")
    helper.write_text(
        helper.read_text(encoding="utf-8").replace(
            "int helper(int value)", "int helper(int value, int extra)"
        ),
        encoding="utf-8",
    )
    v3 = _facts(work, "rev3")
    helper.write_text(
        helper.read_text(encoding="utf-8") + "\nint extra_entry(void) { return 0; }\n",
        encoding="utf-8",
    )
    v4 = _facts(work, "rev4")
    deps = PageDeps(page_id=PAGE, snapshot_id=v1.snapshot_id, files={HELPER: "x"})
    assert grade_change(deps, [HELPER], v1, v2) == GRADE_LOW
    assert grade_change(deps, [HELPER], v2, v3) == GRADE_HIGH
    assert grade_change(deps, [HELPER], v3, v4) == GRADE_MEDIUM
    assert grade_change(deps, [HELPER], None, v4) == GRADE_HIGH  # 旧事实不可得按最重处理
    assert grade_change(deps, [HELPER], v1, v2) == GRADE_LOW  # 同输入同结果


def test_changed_files_and_evidence_refs() -> None:
    item = Evidence(id="E1", file="src/a.py", symbol="foo", quote="def foo", line_hint=3)
    plain = Evidence(id="E2", file="src/b.py", quote="x", line_hint=9)
    assert evidence_refs("见 [E1] 与 [E2]，[E9]", _task_meta(evidence=[item, plain])) == [
        "src/a.py:3::foo",
        "src/b.py:9",
    ]  # E9 不在任务包：不登记（由校验器报错）
    facts = RepoFacts(repo_id="r", snapshot_id="r@x", revision="x", extractor_version="facts-v1")
    deps = PageDeps(page_id=PAGE, snapshot_id="r", files={"src/a.py": "old", "src/gone": "y"})
    assert changed_files(deps, facts) == ["src/a.py", "src/gone"]


def test_rebinder_five_levels(work: Path) -> None:
    facts = _facts(work, "rev1")
    empty = _task_meta(snapshot="r@2")
    same = Evidence(id="E1", file="src/a.py", symbol="foo", quote="def foo():\n    pass")
    # ① 同文件同符号同片段 ② 同文件同片段
    meta = _task_meta(
        snapshot="r@2",
        evidence=[
            same,
            Evidence(id="E2", file="src/a.py", symbol="baz", quote="x = 1"),
        ],
    )
    old = [
        Evidence(id="E9", file="src/a.py", symbol="foo", quote="def foo():\n    pass"),
        Evidence(id="E8", file="src/a.py", symbol="bar", quote="x = 1"),
    ]
    rebinder = EvidenceRebinder(facts, lambda _p: "x = 1\n\ndef foo():\n    return 1\n")
    assert rebinder.rebind(old, meta).mapping == {"E9": "E1", "E8": "E2"}
    # ③ 片段仍在文件中 → 追加为新证据，行号取实际位置
    moved = Evidence(id="E5", file="src/a.py", symbol="foo", quote="x = 1\n\ndef foo():")
    r3 = rebinder.rebind([moved], empty)
    assert r3.mapping == {"E5": "E1"} and r3.evidence["E1"].line_hint == 1
    assert r3.changed == frozenset()
    # ④ 片段变了但符号仍在 → 从符号声明行重截片段，记为已变化
    stale_quote = Evidence(id="E5", file=HELPER, symbol="helper", quote="int helper(int v) {")
    r4 = EvidenceRebinder(facts, TaskPackageBuilder(work).read_text).rebind([stale_quote], empty)
    assert r4.mapping["E5"] == "E1" and r4.changed == frozenset({"E5"})
    assert "helper" in r4.evidence["E1"].quote
    # ⑤ 符号也没了 → 失效
    gone = Evidence(id="E6", file=HELPER, symbol="gone", quote="nothing")
    r5 = EvidenceRebinder(facts, lambda _p: None).rebind([gone], empty)
    assert r5.mapping == {"E6": None}


# ================================================================ 一、单元：校验规则正反例


@pytest.fixture
def generated(home: Path, work: Path) -> tuple[RepoFacts, FilesystemPageStore]:
    v1 = _facts(work, "rev1")
    store = FilesystemPageStore("sample")
    plan, pipeline = _pipeline(work, v1, store)
    outcomes = pipeline.run_plan(plan, v1)
    assert all(o.ok for o in outcomes), [(o.task.page_id, o.report) for o in outcomes if not o.ok]
    return v1, store


def _verifier(work: Path, facts: RepoFacts, store: FilesystemPageStore) -> PageVerifier:
    return PageVerifier(facts, work, known_pages=set(store.list_drafts()))


def test_verifier_unchanged_for_pages_without_human_sections(generated, work: Path) -> None:
    facts, store = generated
    page, meta, text, result = _draft(store)
    report = _verifier(work, facts, store).verify(text, result, meta)
    assert report.status == "passed"
    assert not {"protection_mode_legal", "human_section_preserved", "human_evidence_stale"} & set(
        _rules(report)
    )
    assert "code_block_location" not in _rules(report)  # mock 页没有非 mermaid 代码块


def test_human_section_rules_positive_and_negative(generated, work: Path) -> None:
    facts, store = generated
    verifier = _verifier(work, facts, store)
    page, meta, text, result = _draft(store)

    # 正例：supplement 后通过；人工段里的模糊词不触发 fuzzy_word
    supplied = PageMerger().supplement(page, HUMAN_TITLE, NOTE)
    text, result = dump_page(supplied)
    report = verifier.verify(text, result, meta)
    assert report.status == "passed", report.issues
    assert "fuzzy_word" not in _rules(report)

    # 反例 1：人工段被改动 → 哈希不一致
    sections = list(split_sections(supplied.body))
    index = next(i for i, s in enumerate(sections) if s.title == HUMAN_TITLE)
    sections[index] = Section(HUMAN_TITLE, sections[index].text + "\n被改动了")
    tampered = verifier.verify(_rebody(text, join_sections(sections)), result, meta)
    assert tampered.status == "failed" and "human_section_preserved" in _rules(tampered)

    # 反例 2：声明不满足不变量（generated 却列了人工章节）
    illegal = verifier.verify(
        text.replace("mode: supplemented", "mode: generated", 1), result, meta
    )
    assert illegal.status == "failed" and "protection_mode_legal" in _rules(illegal)

    # 反例 3：列出的人工章节在正文中不存在
    dropped = join_sections(s for s in sections[:index] + sections[index + 1 :])
    missing = verifier.verify(_rebody(text, dropped), result, meta)
    assert missing.status == "failed" and "protection_mode_legal" in _rules(missing)

    # 反例 4：模糊词出现在机器章节 → 仍然报错
    machine = list(split_sections(page.body))
    machine[0] = Section(machine[0].title, machine[0].text + "\n这个模块大概还负责别的。")
    fuzzy = verifier.verify(_rebody(text, join_sections(machine)), result, meta)
    assert fuzzy.status == "failed" and "fuzzy_word" in _rules(fuzzy)


def test_stale_human_evidence_downgrades_to_warning(generated, work: Path) -> None:
    facts, store = generated
    page, meta, _text, _result = _draft(store)
    item = Evidence(
        id="E1", file=HELPER, symbol="helper", quote="int helper(int value)", line_hint=3
    )
    base = _page(f"## {HUMAN_TITLE}\n\n人工备注 [E1]\n\n## 出处\n\n[E1]: {HELPER} · 快照 r@1")
    base = base.model_copy(
        update={"result": PageResult(page_id=PAGE, snapshot="r@1", evidence=[item])}
    )
    refreshed = PageMerger().rewrite_refresh(
        _protect(base, [HUMAN_TITLE]), rebind={"E1": None}, evidence={}, snapshot="r@2"
    )
    text, result = dump_page(refreshed)
    report = _verifier(work, facts, store).verify(text, result, _task_meta("r@2", [item]))
    assert report.status == "passed", report.issues  # 失效引用不阻断
    assert "human_evidence_stale" in _rules(report)
    assert "page_evidence_missing_in_result" not in _rules(report)
    assert next(i for i in report.issues if i.rule == "human_evidence_stale").severity == "warning"


def test_code_block_location_rule(generated, work: Path) -> None:
    facts, store = generated
    verifier = _verifier(work, facts, store)
    page, meta, text, result = _draft(store)

    def with_block(prefix: str) -> VerifyReport:
        sections = list(split_sections(page.body))
        sections.insert(
            1, Section("片段", f"## 片段\n\n{prefix}\n```python\nint helper(int value) {{\n```\n")
        )
        return verifier.verify(_rebody(text, join_sections(sections)), result, meta)

    bare = with_block("入口实现如下：")
    assert bare.status == "passed"  # 存量草稿：只告警
    assert "code_block_location" in _rules(bare)
    assert next(i for i in bare.issues if i.rule == "code_block_location").severity == "warning"
    assert _enforce_strict(bare).status == "failed"  # 生成期：提升为 error
    assert frozenset({"code_block_location"}) == STRICT_AT_GENERATION

    located = with_block("入口实现（src/helper.c:3）：")
    assert "code_block_location" not in _rules(located)
    # 定位写在围栏信息串；mermaid 块不要求定位
    sections = list(split_sections(page.body))
    sections.insert(
        1,
        Section(
            "片段",
            "## 片段\n\n入口实现如下：\n\n```python src/helper.c:3\nint helper() {}\n```\n\n"
            "```mermaid\nflowchart TD\n  A --> B\n```\n",
        ),
    )
    both = verifier.verify(_rebody(text, join_sections(sections)), result, meta)
    assert "code_block_location" not in _rules(both)


# ================================================================ 二、集成：管线


def test_human_section_survives_low_grade_reuse(home: Path, work: Path) -> None:
    v1 = _facts(work, "rev1")
    store = FilesystemPageStore("sample")
    plan1, pipeline1 = _pipeline(work, v1, store)
    assert all(o.ok for o in pipeline1.run_plan(plan1, v1))

    apply_edit(
        store,
        _verifier(work, v1, store),
        PAGE,
        mode=MODE_SUPPLEMENT,
        body_md=NOTE,
        section=HUMAN_TITLE,
    )
    before, _meta, _text, _result = _draft(store)
    before_hash = before.meta.protection.human_sha256 if before.meta.protection else ""

    # 低分级变更：只加一行注释 → 复用并刷新快照，正文逐字节不变、不调模型
    helper = work / HELPER
    helper.write_text(helper.read_text(encoding="utf-8") + "\n// 只是注释\n", encoding="utf-8")
    v2 = _facts(work, "rev2")
    backend = CountingBackend()
    plan2, pipeline2 = _pipeline(work, v2, store, backend, _loader(v1, v2))
    task = next(t for t in plan2.tasks if t.page_id == PAGE)
    assert task.reuse and task.change_grade == GRADE_LOW
    outcome = pipeline2.run_task(task, v2)
    assert outcome.ok and outcome.reused
    assert PAGE not in backend.calls

    after, meta, text, result = _draft(store)
    old_sections = [s for s in split_sections(before.body) if s.title_norm != "出处"]
    new_sections = [s for s in split_sections(after.body) if s.title_norm != "出处"]
    assert [(s.title, s.text, s.marker) for s in new_sections] == [
        (s.title, s.text, s.marker) for s in old_sections
    ]  # 正文逐字节不变（出处段只前移快照号）
    assert before.body.count(v1.revision) == after.body.count(v2.revision)
    assert meta.snapshot_id == v2.snapshot_id
    assert after.meta.snapshot == v2.snapshot_id
    assert after.meta.protection is not None
    assert after.meta.protection.human_sha256 == before_hash
    assert store.load_deps()[PAGE].snapshot_id == v2.snapshot_id
    assert _section_text(after, HUMAN_TITLE) == f"## {HUMAN_TITLE}\n\n{NOTE}"


def test_reuse_verify_failure_upgrades_instead_of_failing(home: Path, work: Path) -> None:
    """依赖未变的复用页刷新后复验失败时，与 low 分级一样升级重生成，而不是整页 FAILED。"""
    v1 = _facts(work, "rev1")
    store = FilesystemPageStore("sample")
    plan1, pipeline1 = _pipeline(work, v1, store)
    assert all(o.ok for o in pipeline1.run_plan(plan1, v1))

    # 在旧页正文里埋一个不存在的证据引用，并把一份「通过」报告直接落盘（模拟历史草稿）
    page, meta, text, result = _draft(store)
    tampered = _rebody(text, page.body.replace("## 出处", "见 [E99]。\n\n## 出处", 1))
    store.stage(
        tampered,
        result,
        VerifyReport(page_id=PAGE, status="passed"),
        meta,
        deps=store.load_deps()[PAGE],
    )

    # 页面依赖不变、只有作用域外文件变化 → 复用（change_grade 为空）
    other = work / "tests" / "test_sample.py"
    other.write_text(other.read_text(encoding="utf-8") + "\n# 无关注释\n", encoding="utf-8")
    v2 = _facts(work, "rev2")
    backend = CountingBackend()
    plan2, pipeline2 = _pipeline(work, v2, store, backend, _loader(v1, v2))
    task = next(t for t in plan2.tasks if t.page_id == PAGE)
    assert task.reuse and task.change_grade == ""
    outcome = pipeline2.run_task(task, v2)
    assert outcome.ok and not outcome.reused
    assert PAGE in backend.calls
    after, meta_after, _text, _result = _draft(store)
    assert "E99" not in after.body
    assert meta_after.snapshot_id == v2.snapshot_id


def test_human_section_survives_medium_regeneration(home: Path, work: Path) -> None:
    v1 = _facts(work, "rev1")
    store = FilesystemPageStore("sample")
    plan1, pipeline1 = _pipeline(work, v1, store)
    assert all(o.ok for o in pipeline1.run_plan(plan1, v1))

    apply_edit(
        store,
        _verifier(work, v1, store),
        PAGE,
        mode=MODE_SUPPLEMENT,
        body_md=NOTE_CITED,
        section=HUMAN_TITLE,
    )
    before, _meta, _text, _result = _draft(store)

    # 新增能力：加一个公开函数 → medium：模型重生成，受影响机器章节取新草稿，人工段原样保留
    helper = work / HELPER
    helper.write_text(
        helper.read_text(encoding="utf-8") + "\nint extra_entry(void) { return 0; }\n",
        encoding="utf-8",
    )
    v2 = _facts(work, "rev2")
    backend = CountingBackend()
    plan2, pipeline2 = _pipeline(work, v2, store, backend, _loader(v1, v2))
    task = next(t for t in plan2.tasks if t.page_id == PAGE)
    assert not task.reuse and task.change_grade == GRADE_MEDIUM
    outcome = pipeline2.run_task(task, v2)
    assert outcome.ok, outcome.report.issues if outcome.report else None
    assert PAGE in backend.calls

    after, meta, text, result = _draft(store)
    assert meta.snapshot_id == v2.snapshot_id
    assert _section_text(after, HUMAN_TITLE) == _section_text(before, HUMAN_TITLE)
    assert after.meta.protection is not None and before.meta.protection is not None
    assert after.meta.protection.human_sha256 == before.meta.protection.human_sha256
    assert "extra_entry" in after.body  # 受影响的机器章节确实取了新草稿
    assert store.load_deps()[PAGE].evidence_refs  # 正文证据定位已登记


def test_rewritten_page_regenerates_without_model(home: Path, work: Path) -> None:
    v1 = _facts(work, "rev1")
    store = FilesystemPageStore("sample")
    plan1, pipeline1 = _pipeline(work, v1, store)
    assert all(o.ok for o in pipeline1.run_plan(plan1, v1))

    page, _meta, _text, _result = _draft(store)
    apply_edit(store, _verifier(work, v1, store), PAGE, mode=MODE_REWRITE, body_md=page.body)
    before, _meta, _text, _result = _draft(store)
    assert before.meta.protection is not None and before.meta.protection.mode == "rewritten"

    helper = work / HELPER
    helper.write_text(
        helper.read_text(encoding="utf-8") + "\nint extra_entry(void) { return 0; }\n",
        encoding="utf-8",
    )
    v2 = _facts(work, "rev2")
    backend = CountingBackend()
    plan2, pipeline2 = _pipeline(work, v2, store, backend, _loader(v1, v2))
    task = next(t for t in plan2.tasks if t.page_id == PAGE)
    outcome = pipeline2.run_task(task, v2)
    assert outcome.ok and outcome.attempts == 0, outcome.report
    assert PAGE not in backend.calls  # 不走模型

    after, meta, _text, _result = _draft(store)
    assert meta.snapshot_id == v2.snapshot_id

    def narrative(text: str) -> str:
        # 出处段由系统维护（快照号、失效加注），其余正文必须逐字不变
        return re.sub(
            r"\[E\d+\]",
            "[E]",
            join_sections(s for s in split_sections(text) if s.title_norm != "出处"),
        )

    assert narrative(after.body) == narrative(before.body)  # 正文逐字不变（证据编号除外）
    assert after.meta.protection is not None
    assert after.meta.protection.human_sha256 == before.meta.protection.human_sha256


def test_model_faking_protection_is_rejected_and_retried(home: Path, work: Path) -> None:
    v1 = _facts(work, "rev1")
    plan = CoveragePlanner().plan(v1)
    task = next(t for t in plan.tasks if t.page_id == PAGE)

    # 第 1 轮伪造 protection → 带错误重试，第 2 轮正常 → 成功
    store = FilesystemPageStore("sample")
    backend = CountingBackend(MockBackend([{"attempt": 1, "kind": FAIL_FAKE_PROTECTION}]))
    _plan, pipeline = _pipeline(work, v1, store, backend)
    outcome = pipeline.run_task(task, v1)
    assert outcome.ok and outcome.attempts == 2

    # 每轮都伪造 → 修复失败，不覆盖旧页面
    kept = store.load_draft(PAGE)
    assert kept is not None
    backend = CountingBackend(
        MockBackend([{"attempt": n, "kind": FAIL_FAKE_PROTECTION} for n in (1, 2, 3)])
    )
    _plan, pipeline = _pipeline(work, v1, store, backend)
    outcome = pipeline.run_task(task, v1)
    assert not outcome.ok and outcome.status.value == "failed"
    assert outcome.report is not None and "draft_protection_declared" in _rules(outcome.report)
    assert store.load_draft(PAGE) == kept  # 修复失败不覆盖旧页面


def test_plan_reuse_rate_low_grade_not_below_high_grade(home: Path, work: Path) -> None:
    """破坏性变更 / 新增能力变更 / 纯内部改动三类，分级决定去向。"""
    v1 = _facts(work, "rev1")
    store = FilesystemPageStore("sample")
    plan1, pipeline1 = _pipeline(work, v1, store)
    assert all(o.ok for o in pipeline1.run_plan(plan1, v1))

    def grades(text: str, revision: str) -> dict[str, str]:
        (work / HELPER).write_text(text, encoding="utf-8")
        facts = _facts(work, revision)
        plan, _pipeline_ = _pipeline(work, facts, store, None, _loader(v1, facts))
        return {t.page_id: (t.change_grade if not t.reuse else "reused") for t in plan.tasks}

    original = (FIXTURES / HELPER).read_text(encoding="utf-8")
    breaking = grades(
        original.replace("int helper(int value)", "int helper(int value, int extra)"), "rev2"
    )
    additive = grades(original + "\nint extra_entry(void) { return 0; }\n", "rev3")
    internal = grades(original + "\n// 只是注释\n", "rev4")

    assert breaking[PAGE] == GRADE_HIGH  # 破坏性：整页重写
    assert additive[PAGE] == GRADE_MEDIUM  # 新增能力：段级替换
    assert internal[PAGE] == "reused"  # 纯内部改动：复用 + 快照刷新
    touched = [pid for pid, _g in internal.items() if pid in breaking]
    low_rate = sum(internal[pid] == "reused" for pid in touched) / len(touched)
    high_rate = sum(breaking[pid] == "reused" for pid in touched) / len(touched)
    assert low_rate >= high_rate
    assert any(pid != PAGE and internal[pid] == "reused" for pid in touched)


# ================================================================ 三、端到端：CLI


def _run(args: list[str], *, cwd: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "codingwiki", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=300,
    )


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True, timeout=30)


def _prepare(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    origin = tmp_path / "origin"
    shutil.copytree(FIXTURES, origin)
    (origin / ".DS_Store").unlink(missing_ok=True)
    _git(origin, "init", "-b", "main")
    _git(origin, "add", ".")
    _git(origin, "commit", "-m", "fixture")
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    (config_dir / "sample.yaml").write_text(
        f"repo_id: sample\nprovider: git\nurl: {origin}\nbranch: main\n", encoding="utf-8"
    )
    env = {
        **os.environ,
        "CODINGWIKI_HOME": str(tmp_path / ".cw"),
        "PYTHONPATH": str(REPO_ROOT / "src"),
    }
    for args in (
        ["repo", "sync", "--repo", "sample", "--config-dir", str(config_dir)],
        ["facts", "extract", "--repo", "sample", "--config-dir", str(config_dir)],
    ):
        done = _run(args, cwd=tmp_path, env=env)
        assert done.returncode == 0, done.stderr
    return config_dir, origin, env


def test_cli_edit_and_sync_back_end_to_end(tmp_path: Path) -> None:
    config_dir, origin, env = _prepare(tmp_path)
    store = FilesystemPageStore("sample", tmp_path / ".cw")
    common = ["--repo", "sample", "--config-dir", str(config_dir)]

    def wiki(*args: str) -> subprocess.CompletedProcess[str]:
        return _run(["wiki", *args], cwd=tmp_path, env=env)

    assert wiki("generate", *common).returncode == 0
    assert wiki("publish", *common).returncode == 0

    # 1) supplement：人工章节入草稿区
    note = tmp_path / "note.md"
    note.write_text(NOTE_CITED, encoding="utf-8")
    edit = wiki(
        "edit",
        *common,
        "--page",
        PAGE,
        "--mode",
        "supplement",
        "--section",
        HUMAN_TITLE,
        "--file",
        str(note),
    )
    assert edit.returncode == 0, edit.stderr
    assert "已写入人工章节" in edit.stdout
    page, _meta, text, _result = _draft(store)
    assert page.meta.protection is not None
    assert page.meta.protection.human_sections == [HUMAN_TITLE]

    # 2) 引用不存在的证据编号 → 退出码 2，页面未变
    bad = tmp_path / "bad.md"
    bad.write_text(NOTE_CITED.replace("[E1]", "[E99]"), encoding="utf-8")
    rejected = wiki(
        "edit",
        *common,
        "--page",
        PAGE,
        "--mode",
        "supplement",
        "--section",
        HUMAN_TITLE,
        "--file",
        str(bad),
    )
    assert rejected.returncode == 2 and "E99" in rejected.stderr
    assert _draft(store)[2] == text
    missing_section = wiki(
        "edit", *common, "--page", PAGE, "--mode", "supplement", "--file", str(note)
    )
    assert missing_section.returncode == 2
    unknown_page = wiki(
        "edit",
        *common,
        "--page",
        "module/nowhere",
        "--mode",
        "supplement",
        "--section",
        "x",
        "--file",
        str(note),
    )
    assert unknown_page.returncode == 2

    # 2b) rewrite 把内容写在出处段之后 → 退出码 2，页面未变（避免导出/站点静默丢弃）
    rewrite_bad = tmp_path / "rewrite_bad.md"
    rewrite_bad.write_text(
        _body([("职责边界", "x"), ("出处", ""), ("附录", "y")]), encoding="utf-8"
    )
    rewrite_rejected = wiki(
        "edit", *common, "--page", PAGE, "--mode", "rewrite", "--file", str(rewrite_bad)
    )
    assert rewrite_rejected.returncode == 2
    assert "出处段必须是最后一节" in rewrite_rejected.stderr
    assert _draft(store)[2] == text

    # 3) 低分级变更：计划显示去向，生成时复用，发布版本里人工段逐字存在
    helper = origin / HELPER
    helper.write_text(helper.read_text(encoding="utf-8") + "\n// 只是注释\n", encoding="utf-8")
    _git(origin, "add", ".")
    _git(origin, "commit", "-m", "comment only")
    assert (
        _run(
            ["repo", "sync", "--repo", "sample", "--config-dir", str(config_dir)],
            cwd=tmp_path,
            env=env,
        ).returncode
        == 0
    )
    extract = _run(
        ["facts", "extract", "--repo", "sample", "--config-dir", str(config_dir)],
        cwd=tmp_path,
        env=env,
    )
    assert extract.returncode == 0, extract.stderr
    planned = wiki("plan", *common)
    assert planned.returncode == 0 and "低分级变更" in planned.stdout
    generated = wiki("generate", *common)
    assert generated.returncode == 0, generated.stderr
    assert "复用" in generated.stdout
    assert wiki("verify", *common).returncode == 0
    assert wiki("publish", *common).returncode == 0
    v2 = store.current_version()
    assert v2 is not None
    published = next(p for p in store.load_published_pages(v2) if p[0] == PAGE)
    released = parse_front_matter(published[2])[1]
    released_section = find_section(split_sections(released), HUMAN_TITLE)
    assert released_section is not None
    assert released_section.text == f"## {HUMAN_TITLE}\n\n{NOTE_CITED}"
    site_page = store.version_dir(v2) / "site" / "pages" / f"{PAGE}.html"
    assert "<!-- codingwiki" not in site_page.read_text(encoding="utf-8")  # 标记不进站点

    # 4) 导出 → 外部编辑 → sync-back 吸收为人工章节
    exported = wiki("export", *common)
    assert exported.returncode == 0, exported.stderr
    edited = tmp_path / "edited"
    shutil.copytree(store.version_dir(v2) / "wiki", edited)
    target = edited / "Module-src.md"
    content = target.read_text(encoding="utf-8")
    start = content.index(f"## {HUMAN_TITLE}")
    end = content.index("\n## ", start)
    target.write_text(
        content[:end].rstrip("\n")
        + "\n发布单已复核。\n\n## 发布检查单\n\n- 跑全量测试\n"
        + content[end:],
        encoding="utf-8",
    )
    sync_back = wiki("sync-back", *common, "--from", str(edited))
    assert sync_back.returncode == 0, sync_back.stderr
    assert "吸收" in sync_back.stdout and "发布检查单" in sync_back.stdout
    page, _meta, _text, _result = _draft(store)
    assert page.meta.protection is not None
    assert page.meta.protection.human_sections == [HUMAN_TITLE, "发布检查单"]
    assert "发布单已复核。" in _section_text(page, HUMAN_TITLE)
    assert wiki("verify", *common).returncode == 0
    again = wiki("sync-back", *common, "--from", str(edited))
    assert again.returncode == 0  # 再次同步：没有新的改动，不重复吸收
    assert "没有发现" in again.stdout
    assert wiki("sync-back", *common, "--from", str(tmp_path / "nowhere")).returncode == 2

    # 5) rewrite：整页接管；已接管的页拒绝 supplement
    full = tmp_path / "full.md"
    full.write_text(_draft(store)[0].body, encoding="utf-8")
    rewrite = wiki("edit", *common, "--page", PAGE, "--mode", "rewrite", "--file", str(full))
    assert rewrite.returncode == 0, rewrite.stderr
    assert _draft(store)[0].meta.protection.mode == "rewritten"  # type: ignore[union-attr]
    refused = wiki(
        "edit",
        *common,
        "--page",
        PAGE,
        "--mode",
        "supplement",
        "--section",
        "x",
        "--file",
        str(note),
    )
    assert refused.returncode == 2 and "rewritten" in refused.stderr
