"""结构规划层领域模型（S40a，优化架构 v1.2 §18.1）。

section 树是 Wiki 的纵向导航结构：根 → 导航域 section → 子 section（模块分类）→ 页面。
页面仍是既有 module/interface/flow/... 类型，section 只做归位，不新增页面。
纯数据模型，无 I/O。
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from codingwiki.domain.wiki import VerifyIssue

STRUCTURE_VERSION = "1"

Importance = Literal["high", "medium", "low"]
_MAX_SECTION_DEPTH = 3  # 根 → section → 子 section；页面挂在任一节点


def _default_languages() -> list[Literal["zh", "en"]]:
    return ["zh"]


class _PlanModel(BaseModel):
    """与领域层其余模型一致：拒绝未知字段、不可变、去首尾空白。"""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class WikiPlanPage(_PlanModel):
    """一个计划页面的结构元数据。goal/hints 只作草拟提示，不是证据。"""

    page: str = Field(min_length=1)
    goal: str = ""
    hints: list[str] = Field(default_factory=list)
    scope: list[str] = Field(default_factory=list)
    parent: str | None = None
    importance: Importance = "medium"
    related_pages: list[str] = Field(default_factory=list)


class WikiSection(_PlanModel):
    """一个导航域节点：标题 + 子节点 + 直接挂载的页面。"""

    key: str = Field(min_length=1)
    title: str = Field(min_length=1)
    children: list[WikiSection] = Field(default_factory=list)
    pages: list[str] = Field(default_factory=list)


class WikiPlanConfig(_PlanModel):
    """一次结构规划：页面元数据 + section 树 + 未挂树页面。"""

    pages: list[WikiPlanPage] = Field(default_factory=list)
    sections: list[WikiSection] | None = None  # None / [] = 空树
    unsectioned: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    template: str = ""
    languages: list[Literal["zh", "en"]] = Field(default_factory=_default_languages)
    full_bilingual: bool = False

    @model_validator(mode="after")
    def _structure_invariants(self) -> WikiPlanConfig:
        page_ids = [item.page for item in self.pages]
        if len(page_ids) != len(set(page_ids)):
            raise ValueError("pages 中的 page 必须唯一")
        sections = list(self.sections or [])
        if len(sections) > 1:
            raise ValueError("sections 只能有一个根节点")
        keys: set[str] = set()
        assigned: list[str] = []

        def walk(node: WikiSection, depth: int) -> None:
            if depth > _MAX_SECTION_DEPTH:
                raise ValueError(f"section 深度超过 {_MAX_SECTION_DEPTH} 级: {node.key}")
            if node.key in keys:
                raise ValueError(f"section key 重复: {node.key}")
            keys.add(node.key)
            for page in node.pages:
                if page in assigned:
                    raise ValueError(f"页面在 section 树中重复挂载: {page}")
                assigned.append(page)
            for child in node.children:
                walk(child, depth + 1)

        for section in sections:
            walk(section, 1)
        overlap = sorted(set(assigned) & set(self.unsectioned))
        if overlap:
            raise ValueError(f"页面同时出现在树内与 unsectioned: {', '.join(overlap[:5])}")
        if len(self.unsectioned) != len(set(self.unsectioned)):
            raise ValueError("unsectioned 中的 page 必须唯一")
        return self

    @property
    def page_ids(self) -> set[str]:
        return {item.page for item in self.pages}

    def page(self, page_id: str) -> WikiPlanPage | None:
        return next((item for item in self.pages if item.page == page_id), None)


class StructureVerifyReport(_PlanModel):
    """结构校验报告：与页面 VerifyReport 同语义，error 存在即 failed。"""

    status: str
    issues: list[VerifyIssue] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    structure_version: str = STRUCTURE_VERSION
    structure_sha256: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "passed"


__all__ = [
    "Importance",
    "STRUCTURE_VERSION",
    "StructureVerifyReport",
    "WikiPlanConfig",
    "WikiPlanPage",
    "WikiSection",
]
