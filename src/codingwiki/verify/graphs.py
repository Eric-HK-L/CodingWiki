"""图产物校验器（S38，优化架构 v1.1 §16.3）。

确定性检查，不调模型。规则对应 §6.2 图组四条 + 语义一条：
graph_renderable / graph_node_exists / graph_edge_grounded（仅 model 图）/
graph_acyclic_layers（warning）/ flow_step_order（flow-detail 页步骤）。
只读：不改图、不落盘，产物由管线/store 持久化。
"""

from __future__ import annotations

import re

from codingwiki.domain.facts import RepoFacts
from codingwiki.domain.graph import GraphDoc
from codingwiki.domain.module_map import ModuleMap
from codingwiki.domain.wiki import VerifyIssue
from codingwiki.generate.graphs import parse_mermaid, sequence_node

GRAPHS_VERSION = "graphs-v1"

_EDGE_CLOSURE_DEPTH = 4  # §6.2：模型草拟边在 facts 调用边闭包内（限深默认 4）
_STEP_ORDER = re.compile(r"^\s*\d+\.\s")
_STEP_LOC = re.compile(r"[（(]([^):`（()]+):(\d+)[）)]")


class GraphVerifier:
    """对单个 GraphDoc 做机械校验；flow_step_order 检查页面正文。"""

    def __init__(self, facts: RepoFacts, module_map: ModuleMap) -> None:
        self._facts = facts
        self._module_keys = set(module_map.module_keys)
        self._symbol_names = {s.name for f in facts.files for s in f.symbols}
        self._file_paths = {f.path for f in facts.files}
        self._module_adj = self._module_adjacency(facts, module_map)
        # sequence 节点的合法集合：符号名/限定名、文件路径与文件名、调用事实参与者（同源归一化）
        call_participants: set[str] = set()
        for f in facts.files:
            for c in f.calls:
                if c.caller:
                    call_participants.add(sequence_node(c.caller))
                call_participants.add(sequence_node(c.callee))
        self._sequence_nodes = (
            self._symbol_names
            | self._file_paths
            | {p.rsplit("/", 1)[-1] for p in self._file_paths}
            | call_participants
        )
        self._direct_calls = {
            (
                sequence_node(c.caller) if c.caller else f.path.rsplit("/", 1)[-1],
                sequence_node(c.callee),
            )
            for f in facts.files
            for c in f.calls
        }

    def verify(self, doc: GraphDoc) -> list[VerifyIssue]:
        issues: list[VerifyIssue] = []
        issues += self._check_renderable(doc)
        issues += self._check_nodes(doc)
        if doc.source == "model":
            issues += self._check_edges_grounded(doc)
        issues += self._check_layer_acyclic(doc)
        return issues

    def verify_flow_steps(self, page_text: str, page_id: str = "") -> list[VerifyIssue]:
        """flow_step_order：步骤引用逐条命中调用事实（error），同文件行号逆序（warning）。

        步骤行 = 顺序列表行（`1. …`）且含「（path:line）」定位；定位必须逐条对应
        facts 中的 CallFact，未命中即与调用事实矛盾。
        """
        issues: list[VerifyIssue] = []
        call_locs = {(c.path, c.line) for f in self._facts.files for c in f.calls}
        steps: list[tuple[str, int]] = []
        for raw in page_text.splitlines():
            if not _STEP_ORDER.match(raw):
                continue
            loc = _STEP_LOC.search(raw)
            if loc:
                steps.append((loc.group(1), int(loc.group(2))))
        for step_path, step_line in steps:
            if (step_path, step_line) not in call_locs:
                issues.append(
                    VerifyIssue(
                        rule="flow_step_order",
                        message=f"步骤引用的调用 {step_path}:{step_line} 不在事实层的调用记录中",
                        suggestion="步骤必须逐条对应真实调用事实；删除该步骤或修正 file:line",
                    )
                )
        last_by_file: dict[str, int] = {}
        for step_path, step_line in steps:
            previous = last_by_file.get(step_path)
            if previous is not None and step_line < previous:
                issues.append(
                    VerifyIssue(
                        rule="flow_step_order",
                        message=(
                            f"步骤顺序与调用事实矛盾：{step_path} 行号 "
                            f"{previous} → {step_line} 逆序"
                        ),
                        severity="warning",
                        suggestion="按调用事实的出现顺序排列步骤",
                    )
                )
            last_by_file[step_path] = max(step_line, previous or step_line)
        return issues

    # ---------------------------------------------------------------- 内部

    def _check_renderable(self, doc: GraphDoc) -> list[VerifyIssue]:
        try:
            parsed = parse_mermaid(doc.mermaid)
        except ValueError as exc:
            return [
                VerifyIssue(
                    rule="graph_renderable",
                    message=f"图 {doc.graph_id} 的 mermaid 无法解析: {exc}",
                    suggestion="只使用 flowchart TD|TB|LR、ID[标签]、-->、subgraph…end 语法",
                )
            ]
        # 节点出现顺序随 subgraph 分组变化，无语义；按集合与边多重集比较
        if sorted(parsed.node_names()) != sorted(doc.nodes) or sorted(
            parsed.edge_names()
        ) != sorted(doc.edges):
            return [
                VerifyIssue(
                    rule="graph_renderable",
                    message=f"图 {doc.graph_id} 的 nodes/edges 与 mermaid 解析结果不一致",
                    suggestion="以 mermaid 原文为准重新装配 GraphDoc",
                )
            ]
        return []

    def _check_nodes(self, doc: GraphDoc) -> list[VerifyIssue]:
        if doc.kind in ("module_deps", "architecture"):
            unknown = [node for node in doc.nodes if node not in self._module_keys]
            if unknown:
                return [
                    VerifyIssue(
                        rule="graph_node_exists",
                        message=f"图 {doc.graph_id} 的节点不在模块映射中: {', '.join(unknown[:5])}",
                        suggestion="节点必须是 module_map.json 里的 module_key",
                    )
                ]
            return []
        # sequence：节点解析到快照符号名/文件路径/文件名/调用事实参与者
        unknown = [node for node in doc.nodes if node not in self._sequence_nodes]
        if unknown:
            return [
                VerifyIssue(
                    rule="graph_node_exists",
                    message=f"图 {doc.graph_id} 的节点解析不到快照内符号/文件: "
                    f"{', '.join(unknown[:5])}",
                    suggestion="节点必须使用事实层存在的符号短名或文件名",
                )
            ]
        return []

    def _check_edges_grounded(self, doc: GraphDoc) -> list[VerifyIssue]:
        if doc.kind in ("module_deps", "architecture"):
            ungrounded = [
                (a, b) for a, b in doc.edges if not self._reachable(a, b, self._module_adj)
            ]
            if ungrounded:
                a, b = ungrounded[0]
                return [
                    VerifyIssue(
                        rule="graph_edge_grounded",
                        message=f"图 {doc.graph_id} 的边 {a}→{b} 不在调用事实闭包内（限深 "
                        f"{_EDGE_CLOSURE_DEPTH}），共 {len(ungrounded)} 条",
                        suggestion="删除无调用事实支撑的边，或改为直接相邻模块",
                    )
                ]
            return []
        ungrounded = [(a, b) for a, b in doc.edges if (a, b) not in self._direct_calls]
        if ungrounded:
            a, b = ungrounded[0]
            return [
                VerifyIssue(
                    rule="graph_edge_grounded",
                    message=f"图 {doc.graph_id} 的时序边 {a}→{b} 不是事实层中的直接调用，"
                    f"共 {len(ungrounded)} 条",
                    suggestion="时序边必须逐条对应 facts 中的 CallFact",
                )
            ]
        return []

    def _check_layer_acyclic(self, doc: GraphDoc) -> list[VerifyIssue]:
        if not doc.layers:
            return []
        layer_edges: set[tuple[str, str]] = set()
        for a, b in doc.edges:
            la, lb = doc.layers.get(a), doc.layers.get(b)
            if la and lb and la != lb:
                layer_edges.add((la, lb))
        if self._has_cycle(layer_edges):
            return [
                VerifyIssue(
                    rule="graph_acyclic_layers",
                    message=f"图 {doc.graph_id} 的层级间依赖存在环（{len(layer_edges)} 条层间边）",
                    severity="warning",
                    suggestion="检查模块依赖方向：上层模块不应被下层模块调用",
                )
            ]
        return []

    @staticmethod
    def _module_adjacency(facts: RepoFacts, module_map: ModuleMap) -> dict[str, set[str]]:
        """全量跨模块调用对邻接表（不是 collaborations 截断集，是闭包判定基线）。"""
        path_to_module: dict[str, str] = {}
        for entry in module_map.entries:
            for path in entry.files:
                path_to_module.setdefault(path, entry.module_key)
        symbol_module: dict[str, str] = {}
        for file in facts.files:
            module = path_to_module.get(file.path)
            if module is None:
                continue
            for symbol in file.symbols:
                symbol_module.setdefault(symbol.symbol_id, module)
        adjacency: dict[str, set[str]] = {key: set() for key in module_map.module_keys}
        for file in facts.files:
            source = path_to_module.get(file.path)
            if source is None:
                continue
            for call in file.calls:
                for target in call.targets:
                    target_module = symbol_module.get(target)
                    if target_module and target_module != source:
                        adjacency.setdefault(source, set()).add(target_module)
        return adjacency

    @staticmethod
    def _reachable(source: str, target: str, adjacency: dict[str, set[str]]) -> bool:
        if source == target:
            return True
        visited: set[str] = set()
        frontier = [source]
        depth = 0
        while frontier and depth <= _EDGE_CLOSURE_DEPTH:
            nxt: list[str] = []
            for node in frontier:
                if node == target:
                    return True
                if node in visited:
                    continue
                visited.add(node)
                nxt.extend(adjacency.get(node, ()))
            frontier = nxt
            depth += 1
        return False

    @staticmethod
    def _has_cycle(edges: set[tuple[str, str]]) -> bool:
        adjacency: dict[str, set[str]] = {}
        for a, b in edges:
            adjacency.setdefault(a, set()).add(b)
        state: dict[str, int] = {}

        def visit(node: str) -> bool:
            if state.get(node) == 1:
                return True
            if state.get(node) == 2:
                return False
            state[node] = 1
            if any(visit(nxt) for nxt in adjacency.get(node, ())):
                return True
            state[node] = 2
            return False

        return any(visit(node) for node in list(adjacency))


__all__ = ["GRAPHS_VERSION", "GraphVerifier"]
