"""索引增量构建（S41）：复用未变块向量，只重嵌新增/变化块。

复用判据：模型名与维度一致、chunk_id 相同、embedding_text 逐字相同。
模型/dim 变化或显式 full 时全量重嵌。
"""

from __future__ import annotations

from dataclasses import dataclass

from codingwiki.domain.rag import Chunk, IndexMeta
from codingwiki.retrieval.ann import AnnIndex, build_ann
from codingwiki.retrieval.embed import EmbeddingBackend


@dataclass(frozen=True)
class BuildStats:
    total: int
    reused: int
    reembedded: int
    removed: int
    full: bool

    @property
    def reuse_ratio(self) -> float:
        return self.reused / self.total if self.total else 0.0


def build_vectors(
    chunks: list[Chunk],
    embedder: EmbeddingBackend,
    *,
    previous: tuple[IndexMeta, list[Chunk], list[list[float]]] | None = None,
    full: bool = False,
) -> tuple[list[list[float]], BuildStats]:
    """返回与新切块一一对应的向量与增量统计。"""
    if not chunks:
        return [], BuildStats(total=0, reused=0, reembedded=0, removed=0, full=True)

    compatible = (
        previous is not None
        and previous[0].embedding_model == embedder.name
        and previous[0].dim == embedder.dim
        and len(previous[1]) == len(previous[2])
    )
    reuse = compatible and not full
    prev_by_id: dict[str, Chunk] = {}
    prev_vectors: dict[str, list[float]] = {}
    if previous is not None:
        prev_by_id = {chunk.chunk_id: chunk for chunk in previous[1]}
        prev_vectors = {
            chunk.chunk_id: vec for chunk, vec in zip(previous[1], previous[2], strict=True)
        }

    vectors: list[list[float]] = []
    pending: list[tuple[int, Chunk]] = []
    reused = 0
    for index, chunk in enumerate(chunks):
        old_chunk = prev_by_id.get(chunk.chunk_id) if reuse else None
        old_vector = prev_vectors.get(chunk.chunk_id) if reuse else None
        if (
            old_chunk is not None
            and old_vector is not None
            and old_chunk.embedding_text == chunk.embedding_text
        ):
            vectors.append(old_vector)
            reused += 1
        else:
            vectors.append([])
            pending.append((index, chunk))

    if pending:
        embedded = embedder.embed([chunk.embedding_text for _, chunk in pending])
        for (index, _chunk), vector in zip(pending, embedded, strict=True):
            vectors[index] = list(vector)

    current_ids = {chunk.chunk_id for chunk in chunks}
    removed = len(set(prev_by_id) - current_ids)
    stats = BuildStats(
        total=len(chunks),
        reused=reused,
        reembedded=len(pending),
        removed=removed,
        full=not reuse,
    )
    return vectors, stats


def select_ann(
    chunks: list[Chunk],
    vectors: list[list[float]],
    *,
    dim: int,
    stats: BuildStats,
    previous: tuple[IndexMeta, list[Chunk], list[list[float]]] | None = None,
    previous_ann: AnnIndex | None = None,
) -> AnnIndex | None:
    """ANN 选择：块全部复用且顺序不变时沿用上一版本，否则按当前向量重建。"""
    if stats.reembedded == 0 and previous_ann is not None and previous is not None:
        same_order = [chunk.chunk_id for chunk in previous[1]] == [
            chunk.chunk_id for chunk in chunks
        ]
        if same_order and previous_ann.count == len(vectors):
            return previous_ann
    return build_ann(vectors, dim=dim)


__all__ = ["BuildStats", "build_vectors", "select_ann"]
