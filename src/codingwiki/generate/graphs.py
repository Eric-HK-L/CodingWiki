"""图产物构建（S38，优化架构 v1.1 §16.2）。

三类图：
- module_deps：确定性（系统直接生成，不经模型），来自 ModuleMap 协作边与 layer 分层；
- sequence：确定性辅助，来自任务包调用事实，供 MockBackend 与降级路径使用；
- architecture / sequence（source=model）：从页面正文 mermaid 围栏块装配，接受 facts 校验。

Mermaid 只接受严格子集（parse_mermaid），其他语法一律 ValueError——这是
graph_renderable 规则的判定基础。全部函数确定性：同输入同输出。
"""

from __future__ import annotations

import re

from codingwiki.domain.facts import CallFact
from codingwiki.domain.graph import GraphDoc, GraphKind
from codingwiki.domain.module_map import ModuleMap

GRAPHS_VERSION = "1"

_MAX_MODULE_NODES = 40

_DIRECTION = re.compile(r"^(flowchart|graph)\s+(TD|TB|LR)$")
_NODE_DEF = re.compile(r"^([A-Za-z0-9_.\-]+)(?:\[([^\]]*)\]|\(([^)]*)\))?$")
_EDGE = re.compile(
    r"^([A-Za-z0-9_.\-]+)(?:\[[^\]]*\]|\([^)]*\))?"
    r"\s*(-->|---|-.->|==>)\s*(?:\|([^|]*)\|\s*)?"
    r"([A-Za-z0-9_.\-]+)(?:\[[^\]]*\]|\([^)]*\))?$"
)
_SUBGRAPH_START = re.compile(r"^subgraph\s+([A-Za-z0-9_.\-]+)(?:\[([^\]]*)\])?$")
_EDGE_IN_LINE = re.compile(r"(-->|---|-.->|==>)")


class MermaidParseError(ValueError):
    """mermaid 文本不在严格子集内。"""


class ParsedMermaid:
    """parse_mermaid 的产物：节点 id、边、subgraph 分组与 id → 标签映射。"""

    __slots__ = ("nodes", "edges", "groups", "labels")

    def __init__(
        self,
        nodes: list[str],
        edges: list[tuple[str, str]],
        groups: dict[str, str],
        labels: dict[str, str],
    ) -> None:
        self.nodes = nodes
        self.edges = edges
        self.groups = groups
        self.labels = labels

    def node_names(self) -> list[str]:
        """语义节点名：有标签用标签（module_key 等），否则用 id。"""
        return [self.labels.get(node, node) for node in self.nodes]

    def edge_names(self) -> list[tuple[str, str]]:
        return [(self.labels.get(a, a), self.labels.get(b, b)) for a, b in self.edges]


def parse_mermaid(text: str) -> ParsedMermaid:
    """解析严格子集 mermaid；越界语法抛 MermaidParseError（=ValueError）。"""
    lines = [line.rstrip() for line in text.strip().splitlines() if line.strip()]
    if not lines or not _DIRECTION.match(lines[0].strip()):
        raise MermaidParseError("首行必须是 'flowchart TD|TB|LR' 或 'graph TD|TB|LR'")
    nodes: list[str] = []
    seen: set[str] = set()
    labels: dict[str, str] = {}
    edges: list[tuple[str, str]] = []
    groups: dict[str, str] = {}
    subgraph: str | None = None

    def add_node(node: str, label: str) -> None:
        label = label.strip().strip('"').strip()
        if node not in seen:
            seen.add(node)
            nodes.append(node)
        if label:
            labels[node] = label
        if subgraph is not None:
            groups[node] = subgraph

    for line_no, raw in enumerate(lines[1:], start=2):
        line = raw.strip()
        if line == "end":
            if subgraph is None:
                raise MermaidParseError(f"第 {line_no} 行：多余的 end")
            subgraph = None
            continue
        sub = _SUBGRAPH_START.match(line)
        if sub:
            if subgraph is not None:
                raise MermaidParseError(f"第 {line_no} 行：subgraph 不允许嵌套")
            subgraph = sub.group(2) or sub.group(1)
            continue
        if line.startswith("subgraph"):
            raise MermaidParseError(f"第 {line_no} 行：subgraph 头格式非法")
        if _EDGE_IN_LINE.search(line):
            match = _EDGE.match(line)
            if not match:
                raise MermaidParseError(f"第 {line_no} 行：边定义无法解析「{line}」")
            add_node(match.group(1), "")
            add_node(match.group(4), "")
            edges.append((match.group(1), match.group(4)))
            continue
        node_match = _NODE_DEF.match(line)
        if node_match:
            add_node(node_match.group(1), node_match.group(2) or node_match.group(3) or "")
            continue
        raise MermaidParseError(f"第 {line_no} 行：无法识别的语句「{line}」")
    if subgraph is not None:
        raise MermaidParseError("subgraph 缺少 end")
    return ParsedMermaid(nodes=nodes, edges=edges, groups=groups, labels=labels)


def render_mermaid(
    nodes: list[str],
    edges: list[tuple[str, str]],
    layers: dict[str, str] | None = None,
) -> str:
    """渲染 flowchart TD：id 做合法化，原节点名放标签；有 layers 时按层 subgraph 分组。"""
    lines = ["flowchart TD"]
    layer_of = layers or {}
    grouped: dict[str, list[str]] = {}
    loose: list[str] = []
    for node in nodes:
        layer = layer_of.get(node)
        if layer:
            grouped.setdefault(layer, []).append(node)
        else:
            loose.append(node)

    def node_line(node: str) -> str:
        return f'    {_safe_id(node)}["{_label_safe(node)}"]'

    for layer in sorted(grouped):
        lines.append(f"    subgraph {layer}[{layer}]")
        for node in grouped[layer]:
            lines.append(node_line(node))
        lines.append("    end")
    for node in loose:
        lines.append(node_line(node))
    for source, target in edges:
        lines.append(f"    {_safe_id(source)} --> {_safe_id(target)}")
    return "\n".join(lines)


def _safe_id(node: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", node) or "n"


def _label_safe(label: str) -> str:
    return label.replace('"', "'").replace("[", "(").replace("]", ")")


def module_deps_graph(module_map: ModuleMap, page_id: str = "architecture") -> GraphDoc:
    """确定性模块依赖图（双轨基线轨）：节点/边来自 ModuleMap，layer 作 subgraph 分组。"""
    degree: dict[str, int] = {}
    edges: list[tuple[str, str]] = []
    for pair in module_map.collaborations:
        edges.append((pair.a, pair.b))
        degree[pair.a] = degree.get(pair.a, 0) + 1
        degree[pair.b] = degree.get(pair.b, 0) + 1
    endpoints = sorted(degree)
    if not endpoints:
        endpoints = module_map.module_keys
    if len(endpoints) > _MAX_MODULE_NODES:
        # 确定性截断：度数降序、键字典序；被裁节点的边一并剔除
        keep = {
            key
            for key, _ in sorted(degree.items(), key=lambda item: (-item[1], item[0]))[
                :_MAX_MODULE_NODES
            ]
        }
        endpoints = sorted(keep)
        edges = [(a, b) for a, b in edges if a in keep and b in keep]
    layers = {
        entry.module_key: entry.layer
        for entry in module_map.entries
        if entry.module_key in set(endpoints) and entry.layer
    }
    mermaid = render_mermaid(endpoints, edges, layers)
    return GraphDoc(
        graph_id="module_deps",
        page_id=page_id,
        kind="module_deps",
        source="deterministic",
        mermaid=mermaid,
        nodes=endpoints,
        edges=edges,
        layers=layers,
    )


def sequence_graph_from_calls(
    page_id: str,
    subject: str,
    calls: list[CallFact],
    graph_id: str = "sequence",
) -> GraphDoc:
    """确定性时序图（降级/Mock 用）：节点 = 调用方/被调方短名，边按调用顺序。"""
    nodes: list[str] = []
    seen: set[str] = set()
    edges: list[tuple[str, str]] = []
    for call in calls[:16]:
        caller = sequence_node(call.caller) if call.caller else call.path.rsplit("/", 1)[-1]
        callee = sequence_node(call.callee)
        if caller not in seen:
            seen.add(caller)
            nodes.append(caller)
        if callee not in seen:
            seen.add(callee)
            nodes.append(callee)
        edges.append((caller, callee))
    if not nodes:
        entry = subject.partition("::")[0].rsplit("/", 1)[-1] or subject
        nodes = [entry]
    mermaid = "\n".join(
        ["flowchart LR"]
        + [f'    {_safe_id(node)}["{_label_safe(node)}"]' for node in nodes]
        + [f"    {_safe_id(a)} --> {_safe_id(b)}" for a, b in edges]
    )
    return GraphDoc(
        graph_id=graph_id,
        page_id=page_id,
        kind="sequence",
        source="deterministic",
        mermaid=mermaid,
        nodes=nodes,
        edges=edges,
    )


def _short(symbol_ref: str) -> str:
    """symbol_id / qualified_name → 尾段短名：`path::name@line` → `name`。"""
    text = symbol_ref.split("::", 1)[1] if "::" in symbol_ref else symbol_ref
    return text.rsplit("@", 1)[0].split("::")[-1]


_NODE_UNSAFE = re.compile(r'[\[\]"\'|`\n\r\t]')


def normalize_sequence_node(text: str) -> str:
    """sequence 节点名归一化（构建与校验共用的唯一实现）。

    未解析调用的 callee 原文可能含括号/引号/换行，会破坏 mermaid 标签往返；
    去危险字符、压空白、截断到 48 字符。图节点与校验器参与者集合必须同源。
    """
    cleaned = _NODE_UNSAFE.sub(" ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # 截断后再 strip：GraphDoc 的 str_strip_whitespace 会剥尾部空白，两侧必须同源
    return cleaned[:48].strip()


def sequence_node(symbol_ref: str) -> str:
    """symbol_id / 调用名 → sequence 图节点名（归一化后）。"""
    return normalize_sequence_node(_short(symbol_ref))


_FENCE = re.compile(r"```mermaid\s*\n([\s\S]*?)```", re.MULTILINE)


def extract_mermaid_blocks(page_text: str) -> list[str]:
    """提取页面正文的 mermaid 围栏块（按出现顺序）。"""
    return [match.group(1).strip() for match in _FENCE.finditer(page_text)]


def assemble_model_graph(
    page_id: str,
    kind: GraphKind,
    mermaid_text: str,
    graph_id: str | None = None,
) -> GraphDoc:
    """页面正文的模型 mermaid 块 → source=model 的 GraphDoc（校验对象，交 GraphVerifier）。

    nodes/edges/layers 以语义节点名（标签）为准：module_deps/architecture 的节点是
    module_key，标签即节点名；无标签时退化为 mermaid id。
    """
    parsed = parse_mermaid(mermaid_text)
    return GraphDoc(
        graph_id=graph_id or f"model-{kind}",
        page_id=page_id,
        kind=kind,
        source="model",
        mermaid=mermaid_text.strip(),
        nodes=parsed.node_names(),
        edges=parsed.edge_names(),
        layers={parsed.labels.get(node, node): layer for node, layer in parsed.groups.items()},
    )


__all__ = [
    "GRAPHS_VERSION",
    "MermaidParseError",
    "ParsedMermaid",
    "assemble_model_graph",
    "extract_mermaid_blocks",
    "module_deps_graph",
    "normalize_sequence_node",
    "parse_mermaid",
    "render_mermaid",
    "sequence_graph_from_calls",
    "sequence_node",
]
