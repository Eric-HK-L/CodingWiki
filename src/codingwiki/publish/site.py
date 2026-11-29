"""静态站点生成（架构文档 v0.7 §17.6）。

把发布版本的 Markdown 页面渲染成可离线打开的 HTML：
- index.html：导航树 + 仓库画像 + 搜索入口；
- pages/<page_id>.html：页面正文，内部链接改写为相对路径；
- source/<path>.html：出处回链的源码行号视图；
- style.css / search.js：无外部依赖，file:// 可直接打开。

不引入 Markdown 依赖：只实现 Wiki 用到的块级/行内语法（标题、段落、列表、表格、
代码块、引用、链接、行内代码、证据编号）。
"""

from __future__ import annotations

import html
import json
import posixpath
import re
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from codingwiki.domain.front_matter import parse_front_matter
from codingwiki.domain.graph import WikiGraph
from codingwiki.domain.sections import is_marker_line
from codingwiki.domain.wiki import VersionIndex
from codingwiki.domain.wiki_plan import WikiPlanConfig, WikiSection

if TYPE_CHECKING:
    from codingwiki.domain.dashboard import DashboardData
    from codingwiki.domain.facts import RepoFacts

_PAGE_TYPES = (
    "module",
    "flow",
    "flow-detail",
    "concept",
    "interface",
    "config",
    "build",
    "test",
    "glossary",
)
_INTERNAL_PREFIX = re.compile(
    r"^(module|interface|flow|flow-detail|concept|config|build|test|overview|home|architecture|glossary|file)/"
)
_EVIDENCE_LINE = re.compile(r"^\[(E\d+)\]:\s+(\S+):(\d+)(.*)$")
_EVIDENCE_REF = re.compile(r"\[(E\d+)\]")
_HEADING = re.compile(r"^(#{1,4})\s+(.+)$")
_LIST = re.compile(r"^(?:-|\*|\d+\.)\s+")
_TABLE_SEP = re.compile(r"^\|(?:\s*:?-+:?\s*\|)+\s*$")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_CODE_SPAN = re.compile(r"`([^`]+)`")
_BOLD = re.compile(r"\*\*([^*]+)\*\*")

_CSS = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0; font: 15px/1.7 -apple-system, "Segoe UI", "PingFang SC", sans-serif;
  color: #1f2328; background: #fbfcfe; }
a { color: #0b62c4; text-decoration: none; }
a:hover { text-decoration: underline; }
header { position: sticky; top: 0; z-index: 2; display: flex; gap: 16px;
  align-items: baseline; padding: 10px 24px; background: #ffffffdd;
  border-bottom: 1px solid #d8dee4; backdrop-filter: blur(8px); }
header strong { font-size: 16px; }
header span { color: #59636e; font-size: 12px; }
main { flex: 1 1 auto; min-width: 0; max-width: 980px; margin: 28px auto 64px; padding: 0; }
.shell { display: flex; align-items: flex-start; gap: 28px; max-width: 1320px;
  margin: 0 auto; padding: 0 24px; }
.sidebar { position: sticky; top: 56px; flex: 0 0 240px; width: 240px;
  max-height: calc(100vh - 80px); overflow: auto; padding: 18px 12px 32px 0;
  border-right: 1px solid #e6eaef; font-size: 13px; }
.sidebar h2 { font-size: 13px; margin: 0 0 8px; color: #59636e; border: 0; padding: 0; }
.sidebar ul { list-style: none; margin: 0; padding-left: 10px; }
.sidebar > nav > ul { padding-left: 0; }
.sidebar li { margin: 2px 0; }
.sidebar details > summary { cursor: pointer; font-weight: 600; color: #32383f; padding: 2px 0; }
.sidebar a[aria-current="page"] { font-weight: 600; color: #0b62c4; }
.crumbs { font-size: 12px; color: #59636e; margin: 0 0 8px; }
.crumbs a { color: #59636e; }
.nav-tree ul { margin: 4px 0 4px 16px; padding-left: 8px; }
.linked-from ul { padding-left: 18px; }
@media (max-width: 900px) {
  .shell { display: block; padding: 0 16px; }
  .sidebar { position: static; width: auto; max-height: none; border-right: 0;
    border-bottom: 1px solid #e6eaef; margin-bottom: 8px; padding-right: 0; }
  main { margin-top: 12px; }
}
h1 { font-size: 28px; line-height: 1.25; margin: 8px 0 18px; }
h2 { font-size: 19px; margin: 32px 0 10px; padding-top: 10px; border-top: 1px solid #e6eaef; }
h3 { font-size: 16px; margin: 20px 0 8px; }
p { margin: 8px 0; }
code { font: 13px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace;
  background: #eef1f4; padding: 1px 5px; border-radius: 4px; }
pre { overflow: auto; padding: 14px 16px; background: #f3f5f7; border-radius: 8px; }
pre code { background: transparent; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 14px; }
th, td { border: 1px solid #d8dee4; padding: 7px 9px; text-align: left; vertical-align: top; }
th { background: #f3f6f9; }
blockquote { margin: 12px 0; padding: 8px 14px; border-left: 3px solid #0b62c4;
  background: #f3f7fc; color: #32383f; }
.ev { font-size: 12px; background: #e8f1ff; border-radius: 4px; padding: 0 4px; }
.evidence { padding-left: 0; list-style: none; }
.evidence li { margin: 4px 0; font-size: 13px; color: #4b5560; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 10px; margin: 16px 0; }
.card { border: 1px solid #d8dee4; border-radius: 8px; padding: 10px 12px; background: #fff; }
.card b { display: block; font-size: 20px; }
.nav { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; }
.nav section h3 { margin: 0 0 8px; }
.nav ul { margin: 0; padding-left: 18px; }
.search { display: flex; gap: 8px; margin: 18px 0; }
.search input { flex: 1; padding: 9px 12px; border: 1px solid #d8dee4; border-radius: 8px; }
#results { margin: 0; padding-left: 18px; }
.src { font: 12px/1.6 ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre; }
.src .ln { color: #8b949e; display: inline-block; width: 4.5em; user-select: none; }
.src .line { display: block; }
.src .line:target { background: #fff3bf; }
@media (prefers-color-scheme: dark) {
  body { color: #e6edf3; background: #0d1117; }
  header { background: #161b22dd; border-color: #30363d; }
  code, pre { background: #161b22; }
  th { background: #161b22; } th, td { border-color: #30363d; }
  .card { background: #161b22; border-color: #30363d; }
  blockquote { background: #161b22; color: #c9d1d9; }
  .ev { background: #1f3a5f; }
  .sidebar { border-color: #30363d; }
  .sidebar details > summary { color: #c9d1d9; }
  .crumbs, .crumbs a { color: #8b949e; }
}
"""

_SEARCH_MARKER = "<!--CW_SEARCH-->"

_SEARCH_JS = """
(function () {
  var data = window.CW_SEARCH || { pages: [] };
  var input = document.getElementById('q');
  var out = document.getElementById('results');
  if (!input || !out) return;
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) {
    return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];
  }); }
  input.addEventListener('input', function () {
    var q = input.value.trim().toLowerCase();
    if (!q) { out.innerHTML = ''; return; }
    var hits = data.pages.filter(function (p) {
      return (p.title + ' ' + p.text + ' ' + p.id).toLowerCase().indexOf(q) !== -1;
    }).slice(0, 20);
    out.innerHTML = hits.map(function (p) {
      return '<li><a href="' + esc(p.url) + '">' + esc(p.title) +
        '</a> <code>' + esc(p.id) + '</code></li>';
    }).join('') || '<li>没有匹配页面</li>';
  });
})();
"""


def build_site(
    version_dir: Path,
    index: VersionIndex,
    payload: list[tuple[str, str, str]],
    workdir: Path,
    profile: Mapping[str, object],
    dashboard: DashboardData | None = None,
    facts: RepoFacts | None = None,
    structure: WikiPlanConfig | None = None,
    graph: WikiGraph | None = None,
) -> Path:
    """生成 site/；先写临时目录再原子替换，失败不会破坏旧站点。"""
    tmp = version_dir / "site.tmp"
    site = version_dir / "site"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / "pages").mkdir()
    (tmp / "source").mkdir()

    page_text = {page_id: text for page_id, text, _result in payload}
    result_text = {page_id: result for page_id, _text, result in payload}
    titles = {entry.page_id: entry.title for entry in index.pages}
    known = set(page_text)
    evidence = _evidence_lines(result_text)
    structure = structure or _load_version_structure(version_dir)
    graph = graph or _load_version_graph(version_dir)
    paths = _page_paths(structure) if structure is not None else {}

    (tmp / "style.css").write_text(_CSS, encoding="utf-8")
    _write_source_pages(tmp, workdir, evidence)

    for page_id, text in page_text.items():
        from_dir = posixpath.dirname(f"pages/{page_id}.html")
        body = _page_body(text)
        content = _breadcrumb_html(paths, page_id, from_dir=from_dir)
        content += _render_body(
            body,
            page_id=page_id,
            from_dir=from_dir,
            known=known,
            evidence=evidence,
        )
        # S38：系统附图（如 architecture 的 module_deps）注入页面顶部，随站点可见
        for graph_mmd in sorted((version_dir / "graphs" / page_id).glob("*.mmd")):
            mermaid_text = html.escape(graph_mmd.read_text(encoding="utf-8"))
            content += (
                f'<h2 id="graph-{_esc(graph_mmd.stem)}">图：{_esc(graph_mmd.stem)}</h2>'
                f'<pre class="mermaid" data-page="{_esc(page_id)}">{mermaid_text}</pre>'
            )
        content += _linked_from_html(graph, page_id, titles, from_dir, known)
        page_html = _layout(
            title=titles.get(page_id, page_id),
            repo=index.repo_id,
            version=index.version_id,
            root=posixpath.relpath("index.html", from_dir),
            css=posixpath.relpath("style.css", from_dir),
            sidebar=_sidebar_html(structure, titles, known, from_dir, page_id),
            body=content,
        )
        target = tmp / "pages" / f"{page_id}.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page_html, encoding="utf-8")

    home_body = _page_body(page_text.get("home", ""))
    # 模型写的「导航」段常带任务上下文残留（S36），导航统一由 _nav_html 生成
    home_body = _drop_section(home_body, "导航")
    home_content = _render_body(
        home_body,
        page_id="home",
        from_dir="",
        known=known,
        evidence=evidence,
    )
    home_content = (
        _module_index_html(index, facts, titles) + home_content + _nav_html(index, titles)
    )
    home_html = _layout(
        title=f"{index.repo_id} Repo Wiki",
        repo=index.repo_id,
        version=index.version_id,
        root="index.html",
        css="style.css",
        sidebar=_sidebar_html(structure, titles, known, "", "home"),
        body=_profile_html(index, profile)
        + _dashboard_link(dashboard is not None)
        + _SEARCH_MARKER
        + home_content,
    )
    (tmp / "index.html").write_text(home_html, encoding="utf-8")

    if dashboard is not None:
        dashboard_html = _layout(
            title=f"覆盖率看板 · {index.repo_id}",
            repo=index.repo_id,
            version=index.version_id,
            root="index.html",
            css="style.css",
            sidebar=_sidebar_html(structure, titles, known, "", "dashboard"),
            body=_dashboard_html(dashboard, structure=structure, titles=titles, known=known),
        )
        (tmp / "dashboard.html").write_text(dashboard_html, encoding="utf-8")

    search_pages = [
        {
            "id": page_id,
            "title": titles.get(page_id, page_id),
            "type": page_id.split("/", 1)[0],
            "url": f"pages/{page_id}.html",
            "text": _plain_text(_page_body(text))[:600],
        }
        for page_id, text in page_text.items()
    ]
    search_data = json.dumps(
        {"repo": index.repo_id, "version": index.version_id, "pages": search_pages},
        ensure_ascii=False,
    )
    (tmp / "search.js").write_text(
        f"window.CW_SEARCH = {search_data};\n{_SEARCH_JS}", encoding="utf-8"
    )

    # S40b：Pagefind 可用时接管搜索，缺失或失败时保留 search.js 前端过滤
    search_html = _pagefind_search_html() if _run_pagefind(tmp) else _search_html()
    home_path = tmp / "index.html"
    home_path.write_text(
        home_path.read_text(encoding="utf-8").replace(_SEARCH_MARKER, search_html),
        encoding="utf-8",
    )

    if site.exists():
        shutil.rmtree(site)
    tmp.rename(site)
    return site


# ---------------------------------------------------------------- 页面结构


def _page_body(text: str) -> str:
    if not text.strip():
        return ""
    try:
        _meta, body = parse_front_matter(text)
        return body
    except Exception:  # noqa: BLE001 - 站点渲染不能因单页 front matter 失败而中断
        return text


def _layout(
    *,
    title: str,
    repo: str,
    version: str,
    root: str,
    css: str,
    body: str,
    sidebar: str = "",
) -> str:
    return (
        '<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_esc(title)} · {_esc(repo)}</title>"
        f'<link rel="stylesheet" href="{_esc(css)}">'
        # S38：mermaid 图渲染；离线加载失败时优雅降级为源码展示（pre 原样可见）
        '<script src="https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.min.js" defer></script>'
        "<script defer>"
        "window.addEventListener('load',function(){if(window.mermaid){"
        "mermaid.initialize({startOnLoad:true,theme:'neutral'});}});</script>"
        "</head><body>"
        f'<header><strong><a href="{_esc(root)}">{_esc(repo)} Repo Wiki</a></strong>'
        f"<span>{_esc(version)}</span></header>"
        f'<div class="shell">{sidebar}<main>{body}</main></div></body></html>\n'
    )


def _profile_html(index: VersionIndex, profile: Mapping[str, object]) -> str:
    items = [
        ("快照", index.snapshot_id.split("@", 1)[-1][:8] or index.snapshot_id),
        ("页面", len(index.pages)),
        ("文件", profile.get("files", "-")),
        ("符号", profile.get("symbols", "-")),
        ("调用", profile.get("calls", "-")),
        ("模块", profile.get("modules", "-")),
    ]
    cards = "".join(
        f'<div class="card"><b>{_esc(value)}</b>{_esc(label)}</div>' for label, value in items
    )
    return f'<section class="cards">{cards}</section>'


def _module_index_html(index: VersionIndex, facts: RepoFacts | None, titles: dict[str, str]) -> str:
    """首页模块索引（S36）：按文件数排序，补齐"从介绍到模块"的入口。"""
    if facts is None:
        return ""
    from codingwiki.generate.modules import module_groups

    groups = module_groups(facts)
    rows: list[tuple[str, int, int, str, str]] = []
    for entry in index.pages:
        if not entry.page_id.startswith("module/"):
            continue
        module = entry.page_id[len("module/") :]
        files = groups.get(module, [])
        symbols = sum(len(file.symbols) for file in files)
        rows.append(
            (
                module,
                len(files),
                symbols,
                f"pages/{entry.page_id}.html",
                titles.get(entry.page_id, entry.page_id),
            )
        )
    if not rows:
        return ""
    rows.sort(key=lambda item: (-item[1], item[0]))
    body = "".join(
        "<tr>"
        f'<td><a href="{_esc(url)}">{_esc(title)}</a></td>'
        f"<td>{count}</td><td>{symbols or '—'}</td>"
        "</tr>"
        for _module, count, symbols, url, title in rows
    )
    return (
        "<section><h2>模块索引</h2>"
        f"<p>共 {len(rows)} 个模块页，按文件数排序。</p>"
        "<table><thead><tr><th>模块</th><th>文件</th><th>符号</th></tr></thead>"
        f"<tbody>{body}</tbody></table></section>"
    )


def _drop_section(body: str, heading: str) -> str:
    """删除以 ``## <heading>`` 开头的整段（到下一个二级标题为止）。"""
    out: list[str] = []
    skipping = False
    for line in body.splitlines():
        if line.strip().startswith("## "):
            skipping = line.strip()[3:].strip() == heading
        if not skipping:
            out.append(line)
    return "\n".join(out)


def _search_html() -> str:
    return (
        '<section><h2>搜索</h2><div class="search">'
        '<input id="q" type="search" placeholder="输入模块名、符号或配置键">'
        '</div><ul id="results"></ul></section>'
        '<script src="search.js"></script>'
    )


def _dashboard_link(available: bool) -> str:
    if not available:
        return ""
    return (
        '<section><p><a href="dashboard.html">'
        "覆盖率看板（C0–C3 矩阵 / 评测 / 任务）</a></p></section>"
    )


def _dashboard_html(
    data: DashboardData,
    *,
    structure: WikiPlanConfig | None = None,
    titles: Mapping[str, str] | None = None,
    known: set[str] | None = None,
) -> str:
    """看板页（架构 §19.1、§19.4）：版本信息 + 结构下钻 + 覆盖矩阵 + 评测 + 最近任务。"""
    titles = titles or {}
    known = known or set()

    def _cell(covered: int, total: int) -> str:
        pct = f"（{covered / total:.0%}）" if total else ""
        return f"{covered}/{total}{pct}"

    def _module_cell(module: str) -> str:
        page_id = f"module/{module}"
        if module != "total" and page_id in known:
            return f'<a href="pages/{_esc(page_id)}.html">{_esc(module)}</a>'
        return _esc(module)

    coverage_rows = "".join(
        "<tr>"
        f"<td>{_module_cell(row.module)}</td>"
        f"<td>{_cell(row.files_total, row.files_total)}</td>"
        f"<td>{_cell(row.files_covered, row.files_total)}</td>"
        f"<td>{_cell(row.public_covered, row.public_total)}</td>"
        f"<td>{_cell(row.entries_covered, row.entries_total)}</td>"
        "</tr>"
        for row in data.coverage
    )
    coverage_table = (
        "<table><thead><tr><th>模块</th><th>C0 已登记</th>"
        "<th>C1 已说明（文件）</th><th>C2 已说清接口（公开符号）</th>"
        "<th>C3 已说清流程（入口）</th></tr></thead>"
        f"<tbody>{coverage_rows}</tbody></table>"
    )

    if data.eval_summary is not None:
        evaluation = data.eval_summary

        def _metric(value: float | None) -> str:
            return "n/a" if value is None else f"{value:.1%}"

        eval_body = (
            "<table><tbody>"
            f"<tr><td>金标准集</td><td>{_esc(evaluation.set_id)}</td></tr>"
            f"<tr><td>Recall@k</td><td>{_metric(evaluation.recall_at_k)}</td></tr>"
            f"<tr><td>MRR</td><td>{_metric(evaluation.mrr)}</td></tr>"
            f"<tr><td>nDCG@k</td><td>{_metric(evaluation.ndcg_at_k)}</td></tr>"
            f"<tr><td>拒答准确率</td><td>{_metric(evaluation.refusal_accuracy)}</td></tr>"
            f"<tr><td>出处有效率</td><td>{_metric(evaluation.citation_valid_rate)}</td></tr>"
            "</tbody></table>"
        )
    else:
        eval_body = "<p>未评测（运行 codingwiki eval 后重新发布可见）</p>"

    if data.job_summary is not None:
        job = data.job_summary
        finished = job.finished_at.isoformat() if job.finished_at else "-"
        job_body = (
            "<table><tbody>"
            f"<tr><td>最近任务</td><td>{_esc(job.job_id)}（{_esc(job.status)}）</td></tr>"
            f"<tr><td>快照</td><td>{_esc(job.snapshot_id or '-')}</td></tr>"
            f"<tr><td>结束时间</td><td>{_esc(finished)}</td></tr>"
            + (f"<tr><td>错误</td><td>{_esc(job.error)}</td></tr>" if job.error else "")
            + "</tbody></table>"
        )
    else:
        job_body = "<p>未运行（运行 codingwiki run 后重新发布可见）</p>"

    pages_line = f"{data.pages_total}（verified {data.pages_verified} / stale {data.pages_stale}）"
    return (
        "<section><h2>版本</h2>"
        "<table><tbody>"
        f"<tr><td>版本</td><td>{_esc(data.version_id)}</td></tr>"
        f"<tr><td>快照</td><td>{_esc(data.snapshot_id)}</td></tr>"
        f"<tr><td>页面</td><td>{pages_line}</td></tr>"
        f"<tr><td>证据总数</td><td>{data.evidence_total}</td></tr>"
        "</tbody></table></section>"
        f"{_structure_nav_html(structure, titles, known)}"
        f"<section><h2>覆盖率矩阵（缺口 = 每格未覆盖数）</h2>{coverage_table}</section>"
        f"<section><h2>检索评测</h2>{eval_body}</section>"
        f"<section><h2>最近任务（codingwiki run）</h2>{job_body}</section>"
    )


def _structure_nav_html(
    structure: WikiPlanConfig | None, titles: Mapping[str, str], known: set[str]
) -> str:
    """看板「结构导航」：按 section 树下钻到页面（§19.4）。"""
    if structure is None or not structure.sections:
        return ""

    def drill(node: WikiSection) -> str:
        items: list[str] = []
        for page_id in node.pages:
            if page_id in known:
                items.append(
                    f'<li><a href="pages/{_esc(page_id)}.html">'
                    f"{_esc(titles.get(page_id, page_id))}</a></li>"
                )
        for child in node.children:
            inner = drill(child)
            if inner:
                items.append(f"<li><b>{_esc(child.title)}</b><ul>{inner}</ul></li>")
        return "".join(items)

    items: list[str] = []
    for root in structure.sections:
        part = drill(root)
        if part:
            items.append(part)
    if not items:
        return ""
    return (
        "<section><h2>结构导航</h2><p>按结构树下钻到页面。</p>"
        f'<div class="nav-tree"><ul>{"".join(items)}</ul></div></section>'
    )


def _nav_html(index: VersionIndex, titles: dict[str, str]) -> str:
    groups: dict[str, list[str]] = {}
    for entry in index.pages:
        page_id = entry.page_id
        if page_id in {"home", "overview", "architecture"}:
            group = "开始"
        elif page_id.startswith("module/"):
            group = "模块"
        elif page_id.startswith("flow/"):
            group = "流程"
        elif page_id.startswith("interface/"):
            group = "接口"
        else:
            group = "配置 / 构建 / 测试 / 术语"
        groups.setdefault(group, []).append(page_id)
    order = ["开始", "模块", "流程", "接口", "配置 / 构建 / 测试 / 术语"]
    sections: list[str] = []
    for group in order:
        ids = groups.get(group, [])
        if not ids:
            continue
        links = "".join(
            f'<li><a href="pages/{_esc(page_id)}.html">'
            f"{_esc(titles.get(page_id, page_id))}</a></li>"
            for page_id in sorted(ids)
        )
        sections.append(f"<section><h3>{_esc(group)}</h3><ul>{links}</ul></section>")
    return f'<h2>目录</h2><div class="nav">{"".join(sections)}</div>'


# ---------------------------------------------------------------- 树形导航（S40b）


def _page_paths(structure: WikiPlanConfig) -> dict[str, list[str]]:
    """page_id → 根到所属节点的 section 标题链（含根标题）。"""
    paths: dict[str, list[str]] = {}

    def walk(node: WikiSection, trail: list[str]) -> None:
        here = [*trail, node.title]
        for page_id in node.pages:
            paths[page_id] = here
        for child in node.children:
            walk(child, here)

    for root in structure.sections or []:
        walk(root, [])
    return paths


def _sidebar_html(
    structure: WikiPlanConfig | None,
    titles: Mapping[str, str],
    known: set[str],
    from_dir: str,
    current: str,
) -> str:
    """侧栏按结构树渲染：根 → 导航域 → 子 section → 页面（§19.2）。"""
    if structure is None or not structure.sections:
        return ""

    def link(page_id: str) -> str:
        href = posixpath.relpath(f"pages/{page_id}.html", from_dir or ".")
        attr = ' aria-current="page"' if page_id == current else ""
        return f'<li><a href="{_esc(href)}"{attr}>{_esc(titles.get(page_id, page_id))}</a></li>'

    def node_item(node: WikiSection) -> str:
        inner: list[str] = [link(page_id) for page_id in node.pages if page_id in known]
        inner += [child for child in (node_item(child) for child in node.children) if child]
        if not inner:
            return ""
        return (
            f"<li><details open><summary>{_esc(node.title)}</summary>"
            f"<ul>{''.join(inner)}</ul></details></li>"
        )

    items: list[str] = []
    for root in structure.sections:
        items += [link(page_id) for page_id in root.pages if page_id in known]
        items += [child for child in (node_item(child) for child in root.children) if child]

    assigned = set(_page_paths(structure))
    extra = sorted(known - assigned)
    if extra:
        items.append(
            "<li><details open><summary>未归类</summary><ul>"
            + "".join(link(page_id) for page_id in extra)
            + "</ul></details></li>"
        )
    if not items:
        return ""
    return f'<aside class="sidebar"><nav><h2>目录</h2><ul>{"".join(items)}</ul></nav></aside>'


def _breadcrumb_html(paths: dict[str, list[str]], page_id: str, *, from_dir: str) -> str:
    """页面面包屑：首页 / 祖先 section 标题 / 当前节点（§19.2）。"""
    path = paths.get(page_id)
    if not path:
        return ""
    home = posixpath.relpath("index.html", from_dir or ".")
    parts = [f'<a href="{_esc(home)}">首页</a>']
    parts += [f"<span>{_esc(title)}</span>" for title in path[1:]]
    return f'<nav class="crumbs">{" / ".join(parts)}</nav>'


def _linked_from_html(
    graph: WikiGraph | None,
    page_id: str,
    titles: Mapping[str, str],
    from_dir: str,
    known: set[str],
) -> str:
    """「引用本页」区块：graph.links_in 中指向本页的版本内页面（§19.2）。"""
    if graph is None or page_id == "home":
        return ""
    node = graph.pages.get(page_id)
    if node is None:
        return ""
    sources = sorted({src for src in node.links_in if src in known and src != page_id})
    if not sources:
        return ""
    items = "".join(
        f'<li><a href="{_esc(posixpath.relpath(f"pages/{src}.html", from_dir or "."))}">'
        f"{_esc(titles.get(src, src))}</a> <code>{_esc(src)}</code></li>"
        for src in sources
    )
    return f'<section class="linked-from"><h2>引用本页</h2><ul>{items}</ul></section>'


def _load_version_structure(version_dir: Path) -> WikiPlanConfig | None:
    path = version_dir / "structure.json"
    if not path.is_file():
        return None
    try:
        return WikiPlanConfig.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _load_version_graph(version_dir: Path) -> WikiGraph | None:
    path = version_dir / "graph.json"
    if not path.is_file():
        return None
    try:
        return WikiGraph.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _run_pagefind(site: Path) -> bool:
    """Pagefind 可用时在临时站点目录内建索引；缺失或失败返回 False（回落 search.js）。"""
    binary = shutil.which("pagefind")
    if not binary:
        return False
    try:
        result = subprocess.run(
            [binary, "--site", str(site)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and (site / "pagefind" / "pagefind-ui.js").is_file()


def _pagefind_search_html() -> str:
    return (
        '<section><h2>搜索</h2><div id="search"></div></section>'
        '<link rel="stylesheet" href="pagefind/pagefind-ui.css">'
        '<script src="pagefind/pagefind-ui.js"></script>'
        "<script>window.addEventListener('load',function(){"
        "if(window.PagefindUI){new PagefindUI({element:'#search',showSubResults:true});}"
        "});</script>"
    )


# ---------------------------------------------------------------- Markdown


def _render_body(
    body: str,
    *,
    page_id: str,
    from_dir: str,
    known: set[str],
    evidence: dict[str, list[tuple[str, int, str]]],
) -> str:
    narrative, evidence_lines = _split_evidence(body)
    rendered = _render_blocks(narrative, page_id=page_id, from_dir=from_dir, known=known)
    rendered += _render_evidence(evidence_lines, from_dir=from_dir)
    _ = evidence
    return rendered


def _split_evidence(body: str) -> tuple[str, list[str]]:
    marker = "\n## 出处"
    index = body.find(marker)
    if index == -1:
        return body, []
    narrative = body[:index]
    section = body[index + len(marker) :]
    lines = [line.strip() for line in section.splitlines() if line.strip()]
    return narrative, lines


def _render_blocks(text: str, *, page_id: str, from_dir: str, known: set[str]) -> str:
    lines = text.splitlines()
    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if is_marker_line(stripped):
            # S39：stale-section / unmerged 是给人看源码用的系统标记，站点不渲染
            index += 1
            continue
        if stripped.startswith("```"):
            language = stripped[3:].strip()
            index += 1
            code: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code.append(lines[index])
                index += 1
            index += 1
            if language == "mermaid":
                # S38：mermaid 图块——在线时由 mermaid.js 渲染，离线时原样显示源码
                out.append(
                    f'<pre class="mermaid" data-page="{_esc(page_id)}">'
                    f"{html.escape(chr(10).join(code))}</pre>"
                )
                continue
            cls = f' class="language-{_esc(language)}"' if language else ""
            out.append(f"<pre><code{cls}>{html.escape(chr(10).join(code))}</code></pre>")
            continue
        heading = _HEADING.match(stripped)
        if heading:
            level = len(heading.group(1))
            out.append(
                f"<h{level}>{_inline(heading.group(2), page_id, from_dir, known)}</h{level}>"
            )
            index += 1
            continue
        if stripped.startswith("|"):
            table, index = _render_table(lines, index, page_id, from_dir, known)
            out.append(table)
            continue
        if stripped.startswith(">"):
            quote: list[str] = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                quote.append(lines[index].strip().lstrip(">").strip())
                index += 1
            out.append(
                "<blockquote>"
                + _inline(" ".join(quote), page_id, from_dir, known)
                + "</blockquote>"
            )
            continue
        if _LIST.match(stripped):
            ordered = stripped[0].isdigit()
            tag = "ol" if ordered else "ul"
            items: list[str] = []
            while index < len(lines) and _LIST.match(lines[index].strip()):
                item = _LIST.sub("", lines[index].strip(), count=1)
                items.append(f"<li>{_inline(item, page_id, from_dir, known)}</li>")
                index += 1
            out.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue
        paragraph: list[str] = [stripped]
        index += 1
        while index < len(lines):
            candidate = lines[index].strip()
            if (
                not candidate
                or candidate.startswith(("```", "|", ">"))
                or _HEADING.match(candidate)
                or _LIST.match(candidate)
            ):
                break
            paragraph.append(candidate)
            index += 1
        out.append(f"<p>{_inline(' '.join(paragraph), page_id, from_dir, known)}</p>")
    return "\n".join(out)


def _render_table(
    lines: list[str], start: int, page_id: str, from_dir: str, known: set[str]
) -> tuple[str, int]:
    rows: list[list[str]] = []
    index = start
    while index < len(lines) and lines[index].strip().startswith("|"):
        raw = lines[index].strip().strip("|")
        if not _TABLE_SEP.match(lines[index].strip()):
            rows.append([cell.strip() for cell in raw.split("|")])
        index += 1
    if not rows:
        return "", index
    header = "".join(f"<th>{_inline(cell, page_id, from_dir, known)}</th>" for cell in rows[0])
    body = "".join(
        "<tr>"
        + "".join(f"<td>{_inline(cell, page_id, from_dir, known)}</td>" for cell in row)
        + "</tr>"
        for row in rows[1:]
    )
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>", index


def _render_evidence(lines: list[str], *, from_dir: str) -> str:
    if not lines:
        return ""
    items: list[str] = []
    for line in lines:
        match = _EVIDENCE_LINE.match(line)
        if not match:
            continue
        evidence_id, path, line_no, rest = match.groups()
        url = posixpath.relpath(f"source/{path}.html", from_dir or ".")
        target = f"{url}#L{line_no}" if _source_exists_hint(path) else url
        items.append(
            f'<li id="{_esc(evidence_id)}">[{_esc(evidence_id)}]: '
            f'<a href="{_esc(target)}">{_esc(path)}:{_esc(line_no)}</a>'
            f"{_esc(rest)}</li>"
        )
    if not items:
        return ""
    return '<h2>出处</h2><ul class="evidence">' + "".join(items) + "</ul>"


def _source_exists_hint(_path: str) -> bool:
    # 源码页是否真的生成由 _write_source_pages 决定；链接先带上 #L，缺失时浏览器停在页首
    return True


def _inline(text: str, page_id: str, from_dir: str, known: set[str]) -> str:
    codes: list[str] = []

    def protect(match: re.Match[str]) -> str:
        codes.append(html.escape(match.group(1)))
        return f"\x00CODE{len(codes) - 1}\x00"

    protected = _CODE_SPAN.sub(protect, text)
    escaped = html.escape(protected)

    def link(match: re.Match[str]) -> str:
        label = match.group(1)
        target = html.unescape(match.group(2))
        href = _href(target, page_id, from_dir, known)
        return f'<a href="{_esc(href)}">{label}</a>'

    escaped = _LINK.sub(link, escaped)
    escaped = _BOLD.sub(r"<strong>\1</strong>", escaped)

    def evidence(match: re.Match[str]) -> str:
        ref = match.group(1)
        return f'<a class="ev" href="#{_esc(ref)}">[{_esc(ref)}]</a>'

    escaped = _EVIDENCE_REF.sub(evidence, escaped)
    for idx, code in enumerate(codes):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", f"<code>{code}</code>")
    _ = page_id
    return escaped


def _href(target: str, page_id: str, from_dir: str, known: set[str]) -> str:
    if target.startswith(("http://", "https://", "mailto:", "#")):
        return target
    if _INTERNAL_PREFIX.match(target):
        clean, _sep, anchor = target.partition("#")
        if clean in known:
            rel = posixpath.relpath(f"pages/{clean}.html", from_dir or ".")
            return rel + (f"#{anchor}" if anchor else "")
    return target


def _plain_text(markdown: str) -> str:
    text = re.sub(r"```[\s\S]*?```", " ", markdown)
    text = re.sub(r"^## 出处[\s\S]*$", " ", text, flags=re.MULTILINE)
    text = re.sub(r"[#>*_`|]", " ", text)
    return " ".join(text.split())


# ---------------------------------------------------------------- 源码页


def _evidence_lines(result_text: dict[str, str]) -> dict[str, list[tuple[str, int, str]]]:
    files: dict[str, list[tuple[str, int, str]]] = {}
    for text in result_text.values():
        try:
            data = json.loads(text)
        except (ValueError, TypeError):
            continue
        for item in data.get("evidence", []) or []:
            if not isinstance(item, dict):
                continue
            path = str(item.get("file", ""))
            line = int(item.get("line_hint", 0) or 0)
            symbol = str(item.get("symbol", ""))
            if path:
                files.setdefault(path, []).append((symbol, line, str(item.get("id", ""))))
    return files


def _write_source_pages(
    site: Path, workdir: Path, evidence: dict[str, list[tuple[str, int, str]]]
) -> None:
    for path, rows in evidence.items():
        source = (workdir / path).resolve()
        if not str(source).startswith(str(workdir.resolve())) or not source.is_file():
            continue
        try:
            text = source.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        rendered = []
        for number, line in enumerate(lines, start=1):
            rendered.append(
                f'<span class="line" id="L{number}"><span class="ln">{number}</span>'
                f"{html.escape(line)}</span>"
            )
        target = site / "source" / f"{path}.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        # 源码页落在 source/<path>.html，相对路径必须从 source/ 这一层起算
        page_dir = posixpath.dirname(f"source/{path}.html")
        back = posixpath.relpath("index.html", page_dir)
        body = (
            f"<h1>{_esc(path)}</h1>"
            f'<p><a href="{back}">返回首页</a></p>'
            f'<pre class="src">{"".join(rendered)}</pre>'
        )
        target.write_text(
            _layout(
                title=path,
                repo="source",
                version=f"{len(rows)} 条证据",
                root=posixpath.relpath("index.html", page_dir),
                css=posixpath.relpath("style.css", page_dir),
                body=body,
            ),
            encoding="utf-8",
        )


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


__all__ = ["build_site"]
