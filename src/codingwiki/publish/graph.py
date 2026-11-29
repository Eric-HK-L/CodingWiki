"""页面引用图谱构建（S40a，优化架构 v1.2 §18.4）。

WikiGraph 是版本产物：pages.links_in / links_out 提供横向导航，modules 提供模块页与
协作模块的对应关系。内部链接正则与发布门禁同源（INTERNAL_LINK），避免两套解析。
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from codingwiki.domain.graph import WikiGraph, WikiModuleEntry, WikiPageLinks
from codingwiki.domain.module_map import ModuleMap
from codingwiki.domain.wiki import Page

INTERNAL_LINK = re.compile(
    r"\[[^\]]*\]\(("
    r"(?:module|interface|flow|flow-detail|concept|config|build|test|howto|adr|file)/[^)\s]+"
    r"|home|overview|architecture|glossary"
    r")\)"
)

_MODULE_PREFIX = "module/"


class WikiGraphBuilder:
    """从已校验页面、ModuleMap 与结构相关页构建引用图谱。确定性：同输入同输出。

    `related`（结构规划层的 related_pages）是正文链接之外的确定性补充边：
    存量页面正文可能没有互链，结构关系仍应体现在 links_in/links_out 中。
    """

    def build(
        self,
        pages: list[Page],
        module_map: ModuleMap,
        related: Mapping[str, Sequence[str]] | None = None,
    ) -> WikiGraph:
        page_ids = {page.meta.id for page in pages}
        planned = related or {}
        links_out: dict[str, list[str]] = {}
        for page in pages:
            targets = {
                link
                for link in INTERNAL_LINK.findall(page.body)
                if link in page_ids and link != page.meta.id
            }
            targets.update(
                link
                for link in planned.get(page.meta.id, [])
                if link in page_ids and link != page.meta.id
            )
            links_out[page.meta.id] = sorted(targets)
        links_in: dict[str, list[str]] = {page_id: [] for page_id in page_ids}
        for source, targets_out in links_out.items():
            for target in targets_out:
                links_in[target].append(source)

        page_links = {
            page.meta.id: WikiPageLinks(
                links_out=links_out[page.meta.id],
                links_in=sorted(links_in[page.meta.id]),
                kind=page.meta.type.value,
            )
            for page in pages
        }
        modules: dict[str, WikiModuleEntry] = {}
        for page in pages:
            if not page.meta.id.startswith(_MODULE_PREFIX):
                continue
            module = page.meta.id[len(_MODULE_PREFIX) :]
            deps = sorted(
                pair.b if pair.a == module else pair.a
                for pair in module_map.collaborations
                if module in (pair.a, pair.b)
            )
            modules[module] = WikiModuleEntry(pages=[page.meta.id], deps=deps)
        return WikiGraph(pages=page_links, modules=modules)


__all__ = ["INTERNAL_LINK", "WikiGraphBuilder"]
