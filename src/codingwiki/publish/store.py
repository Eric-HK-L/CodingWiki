"""页面存储与发布（计划文档 9.12，架构文档 v0.4 13.5）。

布局：
- drafts/pages/<page_id>.md + .result.json/.verify.json/.meta.json/.deps.json
- versions/<version_id>/pages/... + index.json
- current 文件指向当前发布版本

发布走门禁：不通过则中止，旧版本不动（9.12.2/9.12.3）。
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from codingwiki.config.loader import StrictLoader
from codingwiki.domain.graph import GraphDoc, GraphVerifyReport, WikiGraph
from codingwiki.domain.models import ChangeSet
from codingwiki.domain.wiki import (
    PageDeps,
    PageStatus,
    TaskMeta,
    VerifyIssue,
    VerifyReport,
    VersionIndex,
    VersionPageEntry,
)
from codingwiki.domain.wiki_plan import StructureVerifyReport, WikiPlanConfig, WikiSection
from codingwiki.errors import InputError
from codingwiki.publish.graph import INTERNAL_LINK, WikiGraphBuilder
from codingwiki.publish.merge import load_page
from codingwiki.verify.graphs import GRAPHS_VERSION
from codingwiki.verify.structure import structure_sha256

if TYPE_CHECKING:
    from codingwiki.domain.facts import RepoFacts
    from codingwiki.domain.module_map import ModuleMap
    from codingwiki.publish.repo_wiki import RepoWikiTarget

_PAGE_TYPE_CAPS = {"module": 60, "interface": 100, "flow": 120, "flow-detail": 15, "concept": 20}
_MAX_PAGES = 300


class FilesystemPageStore:
    def __init__(self, repo_id: str, base_dir: str | Path | None = None) -> None:
        base = Path(base_dir or os.environ.get("CODINGWIKI_HOME", ".codingwiki")).resolve()
        self._repo_id = repo_id
        self._root = base / "wiki" / repo_id

    @property
    def root(self) -> Path:
        """wiki/<repo>/ 根目录（S37：module_map.json 等仓库级产物落盘处）。"""
        return self._root

    # ---------------------------------------------------------------- 草稿区

    def stage(
        self,
        page_text: str,
        result_text: str,
        report: VerifyReport,
        meta: TaskMeta,
        deps: PageDeps,
        graphs: list[tuple[GraphDoc, list[VerifyIssue]]] | None = None,
    ) -> None:
        if report.status != "passed":
            raise InputError(f"页面 {meta.page_id} 校验未通过，不能入草稿区")
        draft = self._drafts / "pages"
        draft.mkdir(parents=True, exist_ok=True)
        stem = self._stem(meta.page_id)
        stem.parent.mkdir(parents=True, exist_ok=True)
        stem.with_suffix(".md").write_text(page_text, encoding="utf-8")
        # result.json 按原文落盘，保证发布门禁复算的哈希与校验器看到的一致
        stem.with_suffix(".result.json").write_text(result_text, encoding="utf-8")
        _write_json(stem.with_suffix(".verify.json"), report.model_dump_json(indent=2))
        _write_json(stem.with_suffix(".meta.json"), meta.model_dump_json(indent=2))
        _write_json(stem.with_suffix(".deps.json"), deps.model_dump_json(indent=2))
        for doc, graph_issues in graphs or []:
            self.stage_graph(meta.page_id, doc, graph_issues)

    def stage_graph(
        self,
        page_id: str,
        doc: GraphDoc,
        graph_issues: list[VerifyIssue],
    ) -> None:
        """图产物入草稿区：drafts/graphs/<page_id>/<graph_id>.mmd + .verify.json（S38）。"""
        if any(issue.severity == "error" for issue in graph_issues):
            raise InputError(f"页面 {page_id} 的图 {doc.graph_id} 校验未通过，不能入草稿区")
        graph_dir = self._drafts / "graphs" / page_id
        graph_dir.mkdir(parents=True, exist_ok=True)
        (graph_dir / f"{doc.graph_id}.mmd").write_text(doc.mermaid + "\n", encoding="utf-8")
        report = GraphVerifyReport(
            graph_id=doc.graph_id,
            page_id=page_id,
            status="failed" if any(i.severity == "error" for i in graph_issues) else "passed",
            issues=graph_issues,
            graphs_version=GRAPHS_VERSION,
        )
        _write_json(
            (graph_dir / f"{doc.graph_id}.verify.json"),
            report.model_dump_json(indent=2),
        )

    def list_graphs(self, page_id: str | None = None) -> list[str]:
        """列出草稿区图产物："page_id/graph_id.mmd"；page_id 限定单页。"""
        graphs = self._drafts / "graphs"
        if not graphs.is_dir():
            return []
        base = graphs / page_id if page_id else graphs
        if not base.is_dir():
            return []
        return sorted(str(p.relative_to(graphs)) for p in base.rglob("*.mmd"))

    def list_drafts(self) -> list[str]:
        pages = self._drafts / "pages"
        if not pages.is_dir():
            return []
        return sorted(str(p.relative_to(pages))[: -len(".md")] for p in pages.rglob("*.md"))

    def load_draft(self, page_id: str) -> tuple[str, str] | None:
        stem = self._stem(page_id)
        page_path = stem.with_suffix(".md")
        result_path = stem.with_suffix(".result.json")
        if not page_path.is_file() or not result_path.is_file():
            return None
        return (
            page_path.read_text(encoding="utf-8"),
            result_path.read_text(encoding="utf-8"),
        )

    def draft_meta(self, page_id: str) -> TaskMeta | None:
        path = self._stem(page_id).with_suffix(".meta.json")
        if not path.is_file():
            return None
        return TaskMeta.model_validate_json(path.read_text(encoding="utf-8"))

    def remove_draft(self, page_id: str) -> None:
        """删除草稿页的全部文件（S17：接口页 ID 迁移后清理旧页）。"""
        stem = self._stem(page_id)
        for suffix in (".md", ".result.json", ".verify.json", ".meta.json", ".deps.json"):
            stem.with_suffix(suffix).unlink(missing_ok=True)

    def prune_drafts(self, keep: set[str]) -> list[str]:
        """删除不在保留集合内的草稿页，返回被删除的 page_id。"""
        removed = [page_id for page_id in self.list_drafts() if page_id not in keep]
        for page_id in removed:
            self.remove_draft(page_id)
        return removed

    def load_deps(self) -> dict[str, PageDeps]:
        pages = self._drafts / "pages"
        deps: dict[str, PageDeps] = {}
        if not pages.is_dir():
            return deps
        for path in pages.rglob("*.deps.json"):
            try:
                item = PageDeps.model_validate_json(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            deps[item.page_id] = item
        return deps

    # ---------------------------------------------------------------- 结构（S40a）

    def stage_structure(self, config: WikiPlanConfig, report: StructureVerifyReport) -> None:
        """结构树入草稿区：drafts/structure.yaml + .verify.json（§18.5）。"""
        if report.status != "passed":
            raise InputError("结构树校验未通过，不能入草稿区")
        if report.structure_sha256 != structure_sha256(config):
            raise InputError("结构树在通过校验后被修改，不能入草稿区")
        drafts = self._drafts
        drafts.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(config.model_dump(mode="json"), allow_unicode=True, sort_keys=False)
        (drafts / "structure.yaml").write_text(text, encoding="utf-8")
        _write_json(drafts / "structure.verify.json", report.model_dump_json(indent=2))

    def load_structure_draft(self) -> WikiPlanConfig | None:
        path = self._drafts / "structure.yaml"
        if not path.is_file():
            return None
        try:
            data = yaml.load(path.read_text(encoding="utf-8"), Loader=StrictLoader)
            if not isinstance(data, dict):
                raise ValueError("顶层必须是键值对")
            return WikiPlanConfig.model_validate(data)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            raise InputError(f"结构草稿不可读: {path}: {exc}") from exc

    def load_structure_report(self) -> StructureVerifyReport | None:
        path = self._drafts / "structure.verify.json"
        if not path.is_file():
            return None
        try:
            return StructureVerifyReport.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    # ---------------------------------------------------------------- 发布

    def version_dir(self, version_id: str) -> Path:
        return self._root / "versions" / version_id

    def publish(
        self,
        snapshot_id: str,
        *,
        workdir: Path | None = None,
        site_profile: Mapping[str, object] | None = None,
        facts: RepoFacts | None = None,
        repo_wiki: RepoWikiTarget | None = None,
        module_map: ModuleMap | None = None,
    ) -> VersionIndex:
        """发布草稿区。传 workdir 时同时生成离线站点，站点成功后才切 current。

        传 facts 时额外生成覆盖率看板页 dashboard.html（架构 v0.10 §19）；
        facts 缺失时站点不含看板（存量调用路径不受影响）。
        传 repo_wiki 时额外生成 wiki 级 Markdown 文档组 ``wiki/``（S36）。
        """
        page_ids = self.list_drafts()
        if not page_ids:
            raise InputError(f"仓库 {self._repo_id} 草稿区为空，没有可发布的页面")

        entries: list[VersionPageEntry] = []
        payload: list[tuple[str, str, str]] = []  # (page_id, page_text, result_text)
        prompt_versions: dict[str, str] = {}
        deps_map = self.load_deps()
        for page_id in page_ids:
            loaded = self.load_draft(page_id)
            meta = self.draft_meta(page_id)
            report = self._draft_report(page_id)
            if loaded is None or meta is None or report is None:
                raise InputError(f"草稿 {page_id} 文件不完整（缺 page/result/meta/verify）")
            page_text, result_text = loaded
            if report.status != "passed":
                raise InputError(
                    f"草稿 {page_id} 的校验状态为 {report.status}，发布门禁拒绝；"
                    "请先 wiki generate 修复或 wiki verify 复验"
                )
            if (
                not report.page_sha256
                or report.page_sha256 != _sha256(page_text)
                or report.result_sha256 != _sha256(result_text)
            ):
                raise InputError(
                    f"草稿 {page_id} 在通过校验后被修改，发布门禁拒绝；"
                    "请重新 wiki generate 生成该校验通过的页面"
                )
            entries.append(
                VersionPageEntry(
                    page_id=page_id,
                    type=meta.page_type,
                    status=PageStatus.VERIFIED,
                    title=meta.title_hint or page_id,
                    evidence_count=len(meta.evidence),
                )
            )
            payload.append((page_id, page_text, result_text))
            prompt_versions[page_id] = meta.prompt_version

        gate_errors = check_gate(payload)
        graph_errors = self._check_graph_gate(page_ids)
        if graph_errors:
            gate_errors += graph_errors
        structure, structure_errors = self._structure_for_publish(set(page_ids))
        gate_errors += structure_errors
        graph = None
        if module_map is not None:
            pages = []
            for page_id, page_text, result_text in payload:
                try:
                    pages.append(load_page(page_text, result_text))
                except (InputError, ValueError) as exc:
                    gate_errors.append(f"页面 {page_id} 无法解析，不能构建图谱: {exc}")
            if pages:
                related = (
                    {item.page: item.related_pages for item in structure.pages}
                    if structure is not None
                    else None
                )
                graph = WikiGraphBuilder().build(pages, module_map, related)
                gate_errors += check_graph_gate(graph, set(page_ids))
        if gate_errors:
            raise InputError("发布门禁未通过：\n" + "\n".join(f"- {e}" for e in gate_errors))

        revision_part = snapshot_id.split("@", 1)[-1][:8] or "unknown"
        version_id = f"v{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}-{revision_part}"
        version_dir = self._root / "versions" / version_id
        pages_dir = version_dir / "pages"
        for page_id, page_text, result_text in payload:
            stem = pages_dir / page_id
            stem.parent.mkdir(parents=True, exist_ok=True)
            stem.with_suffix(".md").write_text(page_text, encoding="utf-8")
            _write_json(stem.with_suffix(".result.json"), result_text)
            # 版本自包含：deps 落进版本目录，stale 标记不依赖草稿区
            # （草稿会被下一轮 generate 覆盖，S7 §16.3-5）
            deps = deps_map.get(page_id)
            if deps is not None:
                _write_json(stem.with_suffix(".deps.json"), deps.model_dump_json(indent=2))

        index = VersionIndex(
            version_id=version_id,
            repo_id=self._repo_id,
            snapshot_id=snapshot_id,
            pages=entries,
            prompt_versions=prompt_versions,
        )
        _write_json(version_dir / "index.json", index.model_dump_json(indent=2))

        # S40a：结构树与页面引用图谱随版本落盘（自包含，供站点与后续查询消费）
        if structure is not None:
            _write_json(version_dir / "structure.json", structure.model_dump_json(indent=2))
        if graph is not None:
            _write_json(version_dir / "graph.json", graph.model_dump_json(indent=2))

        # S38：图产物随版本落盘 versions/<ver>/graphs/<page_id>/（自包含，不依赖草稿区）
        graphs_root = self._drafts / "graphs"
        if graphs_root.is_dir():
            for page_id in page_ids:
                page_graphs = graphs_root / page_id
                if not page_graphs.is_dir():
                    continue
                target = version_dir / "graphs" / page_id
                target.mkdir(parents=True, exist_ok=True)
                for item in page_graphs.iterdir():
                    if item.is_file():
                        (target / item.name).write_text(
                            item.read_text(encoding="utf-8"), encoding="utf-8"
                        )

        if workdir is not None:
            from codingwiki.publish.site import build_site

            dashboard = None
            if facts is not None:
                from codingwiki.publish.dashboard import build_dashboard

                dashboard = build_dashboard(self._repo_id, facts, index, deps_map)
            build_site(
                version_dir,
                index,
                payload,
                workdir,
                site_profile or {},
                dashboard=dashboard,
                facts=facts,
                structure=structure,
                graph=graph,
            )

        if repo_wiki is not None and facts is not None:
            from codingwiki.publish.repo_wiki import build_repo_wiki

            build_repo_wiki(version_dir, index, payload, facts, repo_wiki)

        (self._root / "current").write_text(version_id, encoding="utf-8")
        return index

    def current_version(self) -> str | None:
        pointer = self._root / "current"
        if not pointer.is_file():
            return None
        version = pointer.read_text(encoding="utf-8").strip()
        return version or None

    def version_index(self, version_id: str) -> VersionIndex | None:
        path = self._root / "versions" / version_id / "index.json"
        if not path.is_file():
            return None
        return VersionIndex.model_validate_json(path.read_text(encoding="utf-8"))

    def list_versions(self) -> list[str]:
        root = self._root / "versions"
        if not root.is_dir():
            return []
        return sorted(p.name for p in root.iterdir() if p.is_dir())

    def load_published_pages(self, version_id: str | None = None) -> list[tuple[str, str, str]]:
        """读取某发布版本（默认当前版本）的全部页面：(page_id, title, page_text)。供索引切块用。"""
        version = version_id or self.current_version()
        if version is None:
            return []
        index = self.version_index(version)
        if index is None:
            return []
        pages_dir = self._root / "versions" / version / "pages"
        pages: list[tuple[str, str, str]] = []
        for entry in index.pages:
            path = (pages_dir / entry.page_id).with_suffix(".md")
            if not path.is_file():
                continue
            pages.append((entry.page_id, entry.title, path.read_text(encoding="utf-8")))
        return pages

    def load_published_structure(self, version_id: str | None = None) -> WikiPlanConfig | None:
        """读取发布版本内的 structure.json（站点/索引共用）；缺失或损坏返回 None。"""
        version = version_id or self.current_version()
        if version is None:
            return None
        path = self._root / "versions" / version / "structure.json"
        if not path.is_file():
            return None
        try:
            return WikiPlanConfig.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def load_published_payload(self, version_id: str | None = None) -> list[tuple[str, str, str]]:
        """读取发布页原文与 result.json：(page_id, page_text, result_text)，供 Repo Wiki 导出。"""
        version = version_id or self.current_version()
        if version is None:
            return []
        index = self.version_index(version)
        if index is None:
            return []
        pages_dir = self._root / "versions" / version / "pages"
        payload: list[tuple[str, str, str]] = []
        for entry in index.pages:
            stem = pages_dir / entry.page_id
            page_path = stem.with_suffix(".md")
            if not page_path.is_file():
                continue
            result_path = stem.with_suffix(".result.json")
            result_text = result_path.read_text(encoding="utf-8") if result_path.is_file() else "{}"
            payload.append((entry.page_id, page_path.read_text(encoding="utf-8"), result_text))
        return payload

    # ---------------------------------------------------------------- 页面生命周期（S7 §16.3-5）

    def load_version_deps(self, version_id: str) -> dict[str, PageDeps]:
        """读取某发布版本内各页面的依赖记录（publish 时随页面落盘）。"""
        pages_dir = self._root / "versions" / version_id / "pages"
        deps: dict[str, PageDeps] = {}
        if not pages_dir.is_dir():
            return deps
        for path in pages_dir.rglob("*.deps.json"):
            try:
                item = PageDeps.model_validate_json(path.read_text(encoding="utf-8"))
            except ValueError:
                continue
            deps[item.page_id] = item
        return deps

    def mark_stale(self, changes: ChangeSet, version_id: str | None = None) -> list[str]:
        """快照 diff 中 deleted/modified/renamed 的文件 → 相关页面标 stale（9.14）。

        只改版本 index.json 里的状态，不动页面内容；返回被标记的 page_id。
        重命名按旧路径算依赖命中（页面引用的是旧路径）。
        """
        version = version_id or self.current_version()
        if version is None:
            raise InputError(f"仓库 {self._repo_id} 还没有发布版本，无页面可标 stale")
        index = self.version_index(version)
        if index is None:
            raise InputError(f"版本 {version} 的 index.json 不存在")

        changed = set(changes.modified) | set(changes.deleted) | set(changes.binary_changed)
        changed.update(old for old, _new in changes.renamed)
        if not changed:
            return []

        deps_map = self.load_version_deps(version)
        marked: list[str] = []
        new_entries: list[VersionPageEntry] = []
        for entry in index.pages:
            deps = deps_map.get(entry.page_id)
            hit = deps is not None and bool(changed.intersection(deps.files))
            if hit and entry.status is not PageStatus.STALE:
                marked.append(entry.page_id)
                new_entries.append(entry.model_copy(update={"status": PageStatus.STALE}))
            else:
                new_entries.append(entry)
        if marked:
            updated = index.model_copy(update={"pages": new_entries})
            _write_json(
                self._root / "versions" / version / "index.json",
                updated.model_dump_json(indent=2),
            )
        return marked

    def rollback(self, to_version_id: str) -> str:
        """把 current 指针切回某个历史版本。版本必须存在；内容不改。"""
        if self.version_index(to_version_id) is None:
            known = ", ".join(self.list_versions()) or "（无）"
            raise InputError(f"版本 {to_version_id} 不存在，无法回滚；已有版本: {known}")
        (self._root / "current").write_text(to_version_id, encoding="utf-8")
        return to_version_id

    # ---------------------------------------------------------------- 内部

    @property
    def _drafts(self) -> Path:
        return self._root / "drafts"

    def _stem(self, page_id: str) -> Path:
        if page_id.startswith("/") or ".." in page_id.split("/"):
            raise InputError(f"非法页面 ID: {page_id}")
        return self._drafts / "pages" / page_id

    def _draft_report(self, page_id: str) -> VerifyReport | None:
        path = self._stem(page_id).with_suffix(".verify.json")
        if not path.is_file():
            return None
        try:
            return VerifyReport.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def _structure_for_publish(self, page_ids: set[str]) -> tuple[WikiPlanConfig | None, list[str]]:
        """结构草稿的发布门禁：报告 passed + 哈希一致 + 与发布页面集相互覆盖（§18.5）。"""
        config = self.load_structure_draft()
        if config is None:
            return None, []
        report = self.load_structure_report()
        if report is None:
            return config, ["结构草稿缺少 structure.verify.json"]
        if not report.passed:
            return config, ["结构草稿校验未通过"]
        if report.structure_sha256 != structure_sha256(config):
            return config, ["结构草稿在通过校验后被修改"]
        return config, check_structure_gate(config, page_ids)

    def _check_graph_gate(self, page_ids: list[str]) -> list[str]:
        """图产物完整（优化架构 v1.1 §6.1）：每个 .mmd 必须有 passed 的 .verify.json。"""
        errors: list[str] = []
        graphs_root = self._drafts / "graphs"
        if not graphs_root.is_dir():
            return errors
        page_set = set(page_ids)
        for mmd in sorted(graphs_root.rglob("*.mmd")):
            rel = mmd.relative_to(graphs_root)
            page_id = str(rel.parent)
            if page_id not in page_set:
                errors.append(f"图产物 {rel} 的所属页面 {page_id} 不在本次发布中")
                continue
            verify_path = mmd.with_suffix(".verify.json")
            if not verify_path.is_file():
                errors.append(f"图产物 {rel} 缺少 .verify.json")
                continue
            try:
                report = GraphVerifyReport.model_validate_json(
                    verify_path.read_text(encoding="utf-8")
                )
            except ValueError:
                errors.append(f"图产物 {rel} 的 .verify.json 不可读")
                continue
            if not report.passed:
                errors.append(f"图产物 {rel} 校验状态为 {report.status}")
        return errors


def check_gate(payload: list[tuple[str, str, str]]) -> list[str]:
    """发布门禁（9.12.3）。payload = [(page_id, page_text, result_text)]。"""
    errors: list[str] = []
    known = {page_id for page_id, _, _ in payload}
    for page_id, page_text, _ in payload:
        for link in sorted(set(INTERNAL_LINK.findall(page_text))):
            if link not in known:
                errors.append(f"{page_id}: 内部链接 {link} 指向不存在的页面")

    if len(payload) > _MAX_PAGES:
        errors.append(f"页面总数 {len(payload)} 超过上限 {_MAX_PAGES}（先调粒度，不要靠删页降数）")
    for page_type, cap in _PAGE_TYPE_CAPS.items():
        count = sum(1 for page_id, _, _ in payload if page_id.startswith(f"{page_type}/"))
        if count > cap:
            errors.append(f"{page_type} 页数 {count} 超过上限 {cap}")
    return errors


def check_structure_gate(config: WikiPlanConfig, page_ids: set[str]) -> list[str]:
    """结构树与发布页面集必须相互覆盖（§6.1 图谱一致性同口径）。"""
    assigned = list(dict.fromkeys(_structure_page_ids(config)))
    errors: list[str] = []
    unknown = sorted(set(assigned) - page_ids)
    if unknown:
        errors.append(
            f"结构树引用了不在本次发布中的页面 {len(unknown)} 个：{'、'.join(unknown[:5])}"
        )
    missing = sorted(page_ids - set(assigned))
    if missing:
        errors.append(
            f"{len(missing)} 个发布页面既未挂树也未标 unsectioned：{'、'.join(missing[:5])}"
        )
    return errors


def check_graph_gate(graph: WikiGraph, page_ids: set[str]) -> list[str]:
    """graph.json 的页面与 links_out 必须落在发布页面集内。"""
    errors: list[str] = []
    for page_id, links in sorted(graph.pages.items()):
        if page_id not in page_ids:
            errors.append(f"图谱包含不在发布中的页面 {page_id}")
        outside = sorted(set(links.links_out) - page_ids)
        if outside:
            errors.append(f"页面 {page_id} 的 links_out 越界：{'、'.join(outside[:5])}")
    return errors


def _structure_page_ids(config: WikiPlanConfig) -> list[str]:
    pages: list[str] = []

    def walk(node: WikiSection) -> None:
        pages.extend(node.pages)
        for child in node.children:
            walk(child)

    for section in config.sections or []:
        walk(section)
    pages.extend(config.unsectioned)
    return pages


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_json(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


__all__ = [
    "FilesystemPageStore",
    "check_gate",
    "check_graph_gate",
    "check_structure_gate",
]
