"""图示体系领域模型（S38，优化架构 v1.1 §16.1）。

GraphDoc 是图产物的校验对象：mermaid 原文为权威，nodes/edges/layers 是
确定性 parser 的解析产物，校验器负责两者一致。纯数据模型，无 I/O。
section_key 为 S40 结构规划层预留的空引用，本阶段恒为 None。
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from codingwiki.domain.wiki import VerifyIssue


class _GraphModel(BaseModel):
    """与领域层其余模型一致：拒绝未知字段、不可变、去首尾空白。"""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


GraphKind = Literal["module_deps", "architecture", "sequence"]
GraphSource = Literal["deterministic", "model"]


class GraphDoc(_GraphModel):
    """一张图的完整描述：页面归属 + 种类 + 来源 + mermaid 原文与解析产物。"""

    graph_id: str = Field(min_length=1)
    page_id: str = Field(min_length=1)
    kind: GraphKind
    source: GraphSource
    mermaid: str = Field(min_length=1)
    nodes: list[str] = Field(default_factory=list)
    edges: list[tuple[str, str]] = Field(default_factory=list)
    layers: dict[str, str] = Field(default_factory=dict)  # node → "L<depth>"
    section_key: str | None = None  # S40 预留，S38 恒为 None

    @model_validator(mode="after")
    def _layers_reference_nodes(self) -> GraphDoc:
        unknown = sorted(set(self.layers) - set(self.nodes))
        if unknown:
            raise ValueError(f"layers 引用了未知节点: {', '.join(unknown[:5])}")
        return self


class GraphVerifyReport(_GraphModel):
    """一张图的校验报告：与页面 VerifyReport 同语义，error 存在即 failed。"""

    graph_id: str = Field(min_length=1)
    page_id: str = Field(min_length=1)
    status: str  # passed / failed
    issues: list[VerifyIssue] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    graphs_version: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "passed"


class WikiPageLinks(_GraphModel):
    """页面引用图谱中的一个页面节点（S40a）。"""

    links_out: list[str] = Field(default_factory=list)
    links_in: list[str] = Field(default_factory=list)
    kind: str = ""


class WikiModuleEntry(_GraphModel):
    """模块节点：对应页面与协作模块（S40a）。"""

    pages: list[str] = Field(default_factory=list)
    deps: list[str] = Field(default_factory=list)


class WikiGraph(_GraphModel):
    """页面引用图谱（versions/<ver>/graph.json），纵向结构树之外的横向导航数据源。"""

    pages: dict[str, WikiPageLinks] = Field(default_factory=dict)
    modules: dict[str, WikiModuleEntry] = Field(default_factory=dict)


__all__ = [
    "GraphDoc",
    "GraphKind",
    "GraphSource",
    "GraphVerifyReport",
    "WikiGraph",
    "WikiModuleEntry",
    "WikiPageLinks",
]
