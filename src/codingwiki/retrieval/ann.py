"""ANN 索引封装（架构 §4.2 / §20.3）。

hnswlib 是可选依赖：缺失时 `create_ann` 回落 `ExactAnnIndex` 并记 warning，
检索行为与精确余弦一致。全部实现在模块内延迟导入，保证零依赖可跑。
"""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from codingwiki.errors import InputError
from codingwiki.retrieval.embed import cosine

logger = logging.getLogger(__name__)

_DEFAULT_M = 16
_DEFAULT_EF_CONSTRUCTION = 100
_DEFAULT_EF = 64


@runtime_checkable
class AnnIndex(Protocol):
    """近邻索引协议：label 为块在索引内的下标，dist 为余弦距离（越小越相近）。"""

    kind: str

    @property
    def params(self) -> dict[str, int]: ...

    @property
    def count(self) -> int: ...

    def build(self, vectors: list[list[float]]) -> None: ...

    def add(self, label: int, vector: list[float]) -> None: ...

    def mark_deleted(self, label: int) -> None: ...

    def search(self, vector: list[float], k: int) -> list[tuple[int, float]]: ...

    def save(self, path: Path) -> None: ...

    def load(self, path: Path) -> None: ...


class ExactAnnIndex:
    """精确余弦索引：无第三方依赖，作为缺库回落与 ANN 对照基线。"""

    kind = "exact"

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise InputError(f"ANN 维度必须为正: {dim}")
        self._dim = dim
        self._vectors: list[list[float]] = []
        self._deleted: set[int] = set()

    @property
    def params(self) -> dict[str, int]:
        return {}

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def count(self) -> int:
        return len(self._vectors)

    def build(self, vectors: list[list[float]]) -> None:
        self._check_dim(vectors)
        self._vectors = [list(vec) for vec in vectors]
        self._deleted.clear()

    def add(self, label: int, vector: list[float]) -> None:
        if label != len(self._vectors):
            raise InputError(f"ANN 标签必须连续: 期望 {len(self._vectors)}，实际 {label}")
        self._check_dim([vector])
        self._vectors.append(list(vector))

    def mark_deleted(self, label: int) -> None:
        if 0 <= label < len(self._vectors):
            self._deleted.add(label)

    def search(self, vector: list[float], k: int) -> list[tuple[int, float]]:
        if len(vector) != self._dim:
            raise InputError(f"查询向量维度 {len(vector)} 与 ANN dim={self._dim} 不一致")
        hits = [
            (index, 1.0 - cosine(vector, vec))
            for index, vec in enumerate(self._vectors)
            if index not in self._deleted
        ]
        hits.sort(key=lambda item: (item[1], item[0]))
        return hits[: max(0, k)]

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps(
                {
                    "kind": self.kind,
                    "dim": self._dim,
                    "vectors": self._vectors,
                    "deleted": sorted(self._deleted),
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

    def load(self, path: Path) -> None:
        payload = json.loads(path.read_text(encoding="utf-8"))
        dim = int(payload.get("dim", 0))
        if dim != self._dim:
            raise InputError(f"ANN 维度不一致: 文件 {dim}，期望 {self._dim}")
        vectors = [[float(x) for x in vec] for vec in payload.get("vectors", [])]
        self._check_dim(vectors)
        self._vectors = vectors
        self._deleted = {int(label) for label in payload.get("deleted", [])}

    def _check_dim(self, vectors: list[list[float]]) -> None:
        for offset, vec in enumerate(vectors):
            if len(vec) != self._dim:
                raise InputError(
                    f"向量维度 {len(vec)} 与 ANN dim={self._dim} 不一致（标签 {offset}）"
                )


class HnswIndex:
    """hnswlib 封装（cosine 空间）。构造与使用均要求 hnswlib 已安装。"""

    kind = "hnsw"

    def __init__(
        self,
        dim: int,
        *,
        m: int = _DEFAULT_M,
        ef: int = _DEFAULT_EF,
        ef_construction: int = _DEFAULT_EF_CONSTRUCTION,
    ) -> None:
        if dim <= 0:
            raise InputError(f"ANN 维度必须为正: {dim}")
        self._dim = dim
        self._m = m
        self._ef = ef
        self._ef_construction = ef_construction
        self._index: Any = None

    @property
    def params(self) -> dict[str, int]:
        return {"M": self._m, "ef": self._ef, "ef_construction": self._ef_construction}

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def count(self) -> int:
        return 0 if self._index is None else int(self._index.get_current_count())

    def build(self, vectors: list[list[float]]) -> None:
        module = _import_hnswlib()
        if module is None:  # pragma: no cover - create_ann 已拦截
            raise InputError("hnswlib 未安装")
        self._check_dim(vectors)
        index = module.Index(space="cosine", dim=self._dim)
        index.init_index(
            max_elements=max(len(vectors), 1),
            M=self._m,
            ef_construction=self._ef_construction,
        )
        index.set_ef(max(self._ef, 1))
        if vectors:
            index.add_items(_to_array(vectors), list(range(len(vectors))))
        self._index = index

    def add(self, label: int, vector: list[float]) -> None:
        if self._index is None:
            self.build([])
        self._check_dim([vector])
        self._index.add_items(_to_array([vector]), [label])

    def mark_deleted(self, label: int) -> None:
        if self._index is not None:
            self._index.mark_deleted(label)

    def search(self, vector: list[float], k: int) -> list[tuple[int, float]]:
        if self._index is None or self.count == 0 or k <= 0:
            return []
        self._check_dim([vector])
        labels, distances = self._index.knn_query(_to_array([vector]), k=min(k, self.count))
        return [
            (int(label), float(dist)) for label, dist in zip(labels[0], distances[0], strict=True)
        ]

    def save(self, path: Path) -> None:
        if self._index is None:
            raise InputError("ANN 尚未构建，无法保存")
        self._index.save_index(str(path))

    def load(self, path: Path) -> None:
        module = _import_hnswlib()
        if module is None:  # pragma: no cover - load_ann 已拦截
            raise InputError("hnswlib 未安装")
        index = module.Index(space="cosine", dim=self._dim)
        index.load_index(str(path))
        index.set_ef(max(self._ef, 1))
        self._index = index

    def _check_dim(self, vectors: list[list[float]]) -> None:
        for offset, vec in enumerate(vectors):
            if len(vec) != self._dim:
                raise InputError(
                    f"向量维度 {len(vec)} 与 ANN dim={self._dim} 不一致（标签 {offset}）"
                )


def _import_hnswlib() -> Any | None:
    try:
        import hnswlib  # type: ignore[import-untyped]
    except ImportError:
        return None
    return hnswlib


def _to_array(vectors: list[list[float]]) -> Any:
    # numpy 是 hnswlib 的运行时依赖；用 importlib 延后导入，避免可选依赖污染 mypy
    numpy = importlib.import_module("numpy")
    return numpy.asarray(vectors, dtype=numpy.float32)


def ann_available() -> bool:
    """hnswlib 是否可用（不可用时检索走精确余弦）。"""
    return _import_hnswlib() is not None


def create_ann(
    *,
    dim: int,
    kind: str = "hnsw",
    m: int = _DEFAULT_M,
    ef: int = _DEFAULT_EF,
    ef_construction: int = _DEFAULT_EF_CONSTRUCTION,
) -> AnnIndex:
    """按 kind 构造 ANN；hnswlib 缺失时记 warning 并回落 ExactAnnIndex。"""
    if kind != "hnsw":
        raise InputError(f"不支持的 ANN 类型: {kind}")
    if not ann_available():
        logger.warning("hnswlib 未安装，ANN 回落精确检索（安装: pip install 'codingwiki[ann]'）")
        return ExactAnnIndex(dim)
    return HnswIndex(dim, m=m, ef=ef, ef_construction=ef_construction)


def build_ann(
    vectors: list[list[float]],
    *,
    dim: int,
    kind: str = "hnsw",
    m: int = _DEFAULT_M,
    ef: int = _DEFAULT_EF,
) -> AnnIndex | None:
    """构建并返回 ANN；无向量或构建失败返回 None（调用方按 exact 处理）。"""
    if not vectors:
        return None
    index = create_ann(dim=dim, kind=kind, m=m, ef=ef)
    try:
        index.build(vectors)
    except (InputError, RuntimeError, ValueError) as exc:
        logger.warning("ANN 构建失败，回落精确检索: %s", exc)
        return None
    return index


def load_ann(path: Path, *, dim: int, kind: str = "hnsw") -> AnnIndex | None:
    """加载 ANN 产物；文件缺失或依赖缺失返回 None，文件损坏抛 InputError。"""
    if not path.is_file():
        return None
    if kind == "exact":
        index: AnnIndex = ExactAnnIndex(dim)
    elif ann_available():
        index = HnswIndex(dim)
    else:
        logger.warning("hnswlib 未安装，索引内的 ANN 产物被忽略，检索回落精确余弦")
        return None
    try:
        index.load(path)
    except (OSError, ValueError, RuntimeError) as exc:
        raise InputError(f"ANN 索引损坏: {path}") from exc
    return index


__all__ = [
    "AnnIndex",
    "ExactAnnIndex",
    "HnswIndex",
    "ann_available",
    "build_ann",
    "create_ann",
    "load_ann",
]
