"""S40b 站点升级：树形侧栏、面包屑、「引用本页」、看板下钻、Pagefind 回落与 Repo Wiki 侧栏。"""

from __future__ import annotations

from pathlib import Path

import pytest

from codingwiki.domain.dashboard import CoverageRow, DashboardData
from codingwiki.domain.facts import RepoFacts
from codingwiki.domain.graph import WikiGraph, WikiPageLinks
from codingwiki.domain.wiki import (
    PageStatus,
    PageType,
    VersionIndex,
    VersionPageEntry,
)
from codingwiki.domain.wiki_plan import WikiPlanConfig, WikiPlanPage, WikiSection
from codingwiki.publish import site as site_module
from codingwiki.publish.repo_wiki import RepoWikiTarget, build_repo_wiki
from codingwiki.publish.site import build_site

SHA = "4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c"
PAGE_TYPES = {
    "home": PageType.HOME,
    "overview": PageType.OVERVIEW,
    "architecture": PageType.ARCHITECTURE,
    "module/src/core": PageType.MODULE,
    "flow/src/main": PageType.FLOW,
}
TITLES = {
    "home": "首页",
    "overview": "项目总览",
    "architecture": "架构",
    "module/src/core": "核心模块",
    "flow/src/main": "主流程",
}


def _structure() -> WikiPlanConfig:
    return WikiPlanConfig(
        pages=[WikiPlanPage(page=page_id) for page_id in PAGE_TYPES],
        sections=[
            WikiSection(
                key="root",
                title="CodingWiki",
                children=[
                    WikiSection(key="start", title="开始", pages=["home", "overview"]),
                    WikiSection(key="architecture", title="架构", pages=["architecture"]),
                    WikiSection(
                        key="modules",
                        title="模块",
                        children=[
                            WikiSection(
                                key="modules/src",
                                title="src",
                                pages=["module/src/core"],
                            )
                        ],
                    ),
                    WikiSection(key="flows", title="流程", pages=["flow/src/main"]),
                ],
            )
        ],
    )


def _graph() -> WikiGraph:
    return WikiGraph(
        pages={
            "architecture": WikiPageLinks(
                links_in=["overview", "module/src/core", "ghost/page"], kind="architecture"
            ),
            "overview": WikiPageLinks(links_in=[], kind="overview"),
            "module/src/core": WikiPageLinks(links_in=["architecture"], kind="module"),
        }
    )


def _index() -> VersionIndex:
    return VersionIndex(
        version_id="v1",
        repo_id="demo",
        snapshot_id=f"demo@{SHA}",
        pages=[
            VersionPageEntry(
                page_id=page_id,
                type=page_type,
                status=PageStatus.VERIFIED,
                title=TITLES[page_id],
            )
            for page_id, page_type in PAGE_TYPES.items()
        ],
    )


def _payload() -> list[tuple[str, str, str]]:
    return [(page_id, f"# {TITLES[page_id]}\n\n正文。\n", "{}") for page_id in PAGE_TYPES]


def _site(tmp_path: Path, **kwargs: object) -> Path:
    version_dir = tmp_path / "version"
    return build_site(
        version_dir,
        _index(),
        _payload(),
        tmp_path / "work",
        {},
        **kwargs,  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------- 侧栏与面包屑


def test_sidebar_renders_structure_tree(tmp_path: Path) -> None:
    site = _site(tmp_path, structure=_structure(), graph=_graph())
    html = (site / "pages" / "module" / "src" / "core.html").read_text(encoding="utf-8")

    assert '<aside class="sidebar">' in html
    sidebar = html.split('<aside class="sidebar">', 1)[1].split("</aside>", 1)[0]
    assert "<summary>开始</summary>" in sidebar
    assert "<summary>架构</summary>" in sidebar
    assert "<summary>模块</summary>" in sidebar
    assert "<summary>src</summary>" in sidebar
    # 树序：开始 → 架构 → 模块 → 流程
    assert (
        sidebar.index("开始")
        < sidebar.index("架构")
        < sidebar.index("模块")
        < sidebar.index("流程")
    )
    # 嵌套页面按自身目录解析相对链接
    assert 'href="../../overview.html"' in sidebar
    assert 'href="core.html" aria-current="page"' in sidebar


def test_breadcrumb_shows_ancestor_sections(tmp_path: Path) -> None:
    site = _site(tmp_path, structure=_structure())
    nested = (site / "pages" / "module" / "src" / "core.html").read_text(encoding="utf-8")
    assert (
        '<nav class="crumbs"><a href="../../../index.html">首页</a> / '
        "<span>模块</span> / <span>src</span></nav>" in nested
    )
    architecture = (site / "pages" / "architecture.html").read_text(encoding="utf-8")
    assert "<span>架构</span></nav>" in architecture
    # 根标题不进面包屑
    assert "<span>CodingWiki</span>" not in architecture


def test_linked_from_uses_graph_links_in(tmp_path: Path) -> None:
    site = _site(tmp_path, structure=_structure(), graph=_graph())
    architecture = (site / "pages" / "architecture.html").read_text(encoding="utf-8")
    assert "引用本页" in architecture
    assert 'href="overview.html"' in architecture
    assert 'href="module/src/core.html"' in architecture
    assert "ghost/page" not in architecture

    overview = (site / "pages" / "overview.html").read_text(encoding="utf-8")
    assert "引用本页" not in overview


def test_sidebar_puts_unassigned_pages_under_other(tmp_path: Path) -> None:
    index = _index().model_copy(
        update={
            "pages": [
                *_index().pages,
                VersionPageEntry(
                    page_id="glossary",
                    type=PageType.GLOSSARY,
                    status=PageStatus.VERIFIED,
                    title="术语",
                ),
            ]
        }
    )
    payload = [*_payload(), ("glossary", "# 术语\n\n正文。\n", "{}")]
    site = build_site(
        tmp_path / "version", index, payload, tmp_path / "work", {}, structure=_structure()
    )
    html = (site / "pages" / "glossary.html").read_text(encoding="utf-8")
    sidebar = html.split('<aside class="sidebar">', 1)[1].split("</aside>", 1)[0]
    assert "未归类" in sidebar
    assert "术语" in sidebar


def test_site_reads_structure_and_graph_from_version_dir(tmp_path: Path) -> None:
    version_dir = tmp_path / "version"
    version_dir.mkdir(parents=True)
    (version_dir / "structure.json").write_text(
        _structure().model_dump_json(indent=2), encoding="utf-8"
    )
    (version_dir / "graph.json").write_text(_graph().model_dump_json(indent=2), encoding="utf-8")

    site = build_site(version_dir, _index(), _payload(), tmp_path / "work", {})
    html = (site / "pages" / "architecture.html").read_text(encoding="utf-8")
    assert '<aside class="sidebar">' in html
    assert "引用本页" in html


def test_site_without_structure_keeps_legacy_navigation(tmp_path: Path) -> None:
    site = _site(tmp_path)
    html = (site / "pages" / "architecture.html").read_text(encoding="utf-8")
    assert '<aside class="sidebar">' not in html
    assert '<nav class="crumbs">' not in html
    assert "引用本页" not in html

    home = (site / "index.html").read_text(encoding="utf-8")
    assert "目录" in home
    assert "search.js" in home
    assert (site / "search.js").is_file()


# ---------------------------------------------------------------- 看板下钻


def test_dashboard_drills_from_section_and_module(tmp_path: Path) -> None:
    data = DashboardData(
        repo_id="demo",
        version_id="v1",
        snapshot_id=f"demo@{SHA}",
        pages_total=len(PAGE_TYPES),
        pages_verified=len(PAGE_TYPES),
        coverage=[
            CoverageRow(module="src/core", files_total=2, files_covered=1),
            CoverageRow(module="total", files_total=2, files_covered=1),
        ],
    )
    site = _site(tmp_path, dashboard=data, structure=_structure(), graph=_graph())
    html = (site / "dashboard.html").read_text(encoding="utf-8")
    assert "结构导航" in html
    assert 'href="pages/module/src/core.html"' in html
    # 模块行下钻：模块名成为模块页链接
    assert '<td><a href="pages/module/src/core.html">src/core</a></td>' in html
    assert "<td>total</td>" in html


# ---------------------------------------------------------------- Pagefind


def test_pagefind_missing_falls_back_to_search_js(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(site_module.shutil, "which", lambda _name: None)
    site = _site(tmp_path)
    home = (site / "index.html").read_text(encoding="utf-8")
    assert '<script src="search.js"></script>' in home
    assert "pagefind-ui.js" not in home
    assert (site / "search.js").is_file()


def test_pagefind_success_takes_over_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = tmp_path / "bin" / "pagefind"
    fake.parent.mkdir()
    fake.write_text(
        "#!/bin/sh\n"
        'site=""\n'
        'while [ "$#" -gt 0 ]; do\n'
        '  if [ "$1" = "--site" ]; then shift; site="$1"; fi\n'
        "  shift\n"
        "done\n"
        'mkdir -p "$site/pagefind"\n'
        'echo "/* ui */" > "$site/pagefind/pagefind-ui.js"\n'
        'echo "/* css */" > "$site/pagefind/pagefind-ui.css"\n'
        "exit 0\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    monkeypatch.setattr(site_module.shutil, "which", lambda _name: str(fake))

    site = _site(tmp_path)
    home = (site / "index.html").read_text(encoding="utf-8")
    assert "pagefind/pagefind-ui.js" in home
    assert "PagefindUI" in home
    assert '<script src="search.js"></script>' not in home
    assert (site / "pagefind" / "pagefind-ui.js").is_file()
    # 回落数据源仍保留
    assert (site / "search.js").is_file()


# ---------------------------------------------------------------- Repo Wiki 侧栏


def _repo_facts() -> RepoFacts:
    from datetime import UTC, datetime

    return RepoFacts(
        snapshot_id=f"demo@{SHA}",
        repo_id="demo",
        revision=SHA,
        extractor_version="test",
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        files=[],
    )


def test_repo_wiki_sidebar_follows_structure(tmp_path: Path) -> None:
    version_dir = tmp_path / "versions" / "v1"
    version_dir.mkdir(parents=True)
    (version_dir / "structure.json").write_text(
        _structure().model_dump_json(indent=2), encoding="utf-8"
    )
    target = RepoWikiTarget.from_repo("demo", "https://github.com/acme/demo.git", SHA)
    out = build_repo_wiki(version_dir, _index(), _payload(), _repo_facts(), target)

    sidebar = (out / "_Sidebar.md").read_text(encoding="utf-8")
    assert "- [首页](Home)" in sidebar
    assert "- **开始**" in sidebar
    assert "  - [项目总览](Overview)" in sidebar
    assert "- **模块**" in sidebar
    assert "  - **src**" in sidebar
    assert "    - [核心模块](Module-src-core)" in sidebar
