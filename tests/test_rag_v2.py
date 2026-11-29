"""S41：切块 v2（上下文头 + AST 边界）、ANN、增量索引与过滤前置测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from codingwiki.domain.facts import FileFacts, RepoFacts, SymbolFact, SymbolKind
from codingwiki.domain.rag import AnnMeta, Chunk, IndexMeta, SearchFilters
from codingwiki.domain.wiki_plan import WikiPlanConfig, WikiSection
from codingwiki.retrieval import (
    BuildStats,
    ExactAnnIndex,
    FilesystemIndexStore,
    HybridSearcher,
    ann_available,
    build_vectors,
    create_ann,
    load_ann,
    select_ann,
)
from codingwiki.retrieval.ann import build_ann
from codingwiki.retrieval.chunking import (
    ChunkBuilder,
    _ast_split,
    _structure_paths,
    _wiki_chunks,
)


def _chunk(
    chunk_id: str,
    text: str = "正文",
    title: str = "标题",
    *,
    module: str = "",
    context_header: str = "",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        source_type="code",
        repo_id="r",
        snapshot_id="r@rev",
        file="a.c",
        module=module,
        title=title,
        text=text,
        start_line=1,
        end_line=2,
        trust_tier="code",
        context_header=context_header,
    )


def _meta(model: str = "fake-d2", dim: int = 2) -> IndexMeta:
    return IndexMeta(
        index_id="i1",
        repo_id="r",
        snapshot_id="r@rev",
        embedding_model=model,
        dim=dim,
        chunk_count=2,
        vocab_size=1,
    )


class _FixedEmbedding:
    """固定查询向量，隔离哈希噪声，便于断言向量路顺序。"""

    name = "fixed-d2"
    dim = 2

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class _CountingEmbedding:
    name = "fake-d2"
    dim = 2

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        return [[float(len(text)), 1.0] for text in texts]


class _RecordingAnn(ExactAnnIndex):
    def __init__(self, dim: int) -> None:
        super().__init__(dim)
        self.calls: list[int] = []

    def search(self, vector: list[float], k: int) -> list[tuple[int, float]]:
        self.calls.append(k)
        return super().search(vector, k)


# ------------------------------------------------------------------ 切块 v2


def test_embedding_text_keeps_legacy_shape_without_header() -> None:
    chunk = _chunk("c1", "body", "Title")
    assert chunk.embedding_text == "Title\nbody"
    assert chunk.reference == "a.c:1-2"

    with_header = _chunk("c2", context_header="module: m / file: a.c / symbol: f")
    assert with_header.embedding_text == "module: m / file: a.c / symbol: f\n标题\n正文"
    # 上下文头不污染引用显示
    assert with_header.reference == "a.c:1-2"


def test_wiki_chunk_context_header_from_section_path() -> None:
    chunks = _wiki_chunks(
        "r", "r@rev", "page-1", "引擎", "# 概述\n正文", section_path=["根", "模块"]
    )
    assert chunks[0].context_header == "section: 根 / 模块 / page: 引擎"
    assert chunks[0].reference == "wiki:page-1"

    without = _wiki_chunks("r", "r@rev", "page-1", "引擎", "# 概述\n正文")
    assert without[0].context_header == "page: 引擎"


def test_structure_paths_map_pages_to_section_trail() -> None:
    structure = WikiPlanConfig(
        sections=[
            WikiSection(
                key="root",
                title="根",
                children=[WikiSection(key="modules", title="模块", pages=["m-1"])],
            )
        ]
    )
    assert _structure_paths(structure) == {"m-1": ["根", "模块"]}
    assert _structure_paths(None) == {}


def _facts(path: str, module: str, symbols: list[SymbolFact]) -> RepoFacts:
    return RepoFacts(
        snapshot_id="r@rev1",
        repo_id="r",
        revision="rev1",
        extractor_version="v1",
        files=[
            FileFacts(
                path=path,
                language="c",
                blob_sha256="b" * 64,
                module=module,
                symbols=symbols,
                line_count=200,
            )
        ],
    )


def test_code_chunk_carries_context_header(tmp_path: Path) -> None:
    path = "src/a.c"
    (tmp_path / "src").mkdir()
    (tmp_path / path).write_text("int add(int a, int b) {\n  return a + b;\n}\n", encoding="utf-8")
    symbol = SymbolFact(
        symbol_id="src/a.c::add@1",
        name="add",
        qualified_name="add",
        kind=SymbolKind.FUNCTION,
        path=path,
        line=1,
        end_line=3,
        signature="int add(int a, int b)",
    )
    chunks = ChunkBuilder(tmp_path).build(_facts(path, "core", [symbol]))
    chunk = chunks[0]
    assert chunk.context_header == f"module: core / file: {path} / symbol: add"
    assert chunk.reference == "src/a.c:1-3"
    assert "return a + b" in chunk.text


def test_ast_split_prefers_child_symbol_boundaries(tmp_path: Path) -> None:
    path = "src/big.h"
    (tmp_path / "src").mkdir()
    lines = [f"// line {index} " + "x" * 70 for index in range(1, 121)]
    (tmp_path / path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    symbols = [
        SymbolFact(
            symbol_id=f"{path}::ns::Big@1",
            name="Big",
            qualified_name="ns::Big",
            kind=SymbolKind.CLASS,
            path=path,
            line=1,
            end_line=120,
            signature="class Big",
        ),
        SymbolFact(
            symbol_id=f"{path}::ns::Big::first@41",
            name="first",
            qualified_name="ns::Big::first",
            parent="ns::Big",
            kind=SymbolKind.METHOD,
            path=path,
            line=41,
            end_line=80,
        ),
        SymbolFact(
            symbol_id=f"{path}::ns::Big::second@81",
            name="second",
            qualified_name="ns::Big::second",
            parent="ns::Big",
            kind=SymbolKind.METHOD,
            path=path,
            line=81,
            end_line=120,
        ),
    ]
    chunks = ChunkBuilder(tmp_path).build(_facts(path, "core", symbols))
    parts = [chunk for chunk in chunks if chunk.symbol == "ns::Big"]
    # 两个子方法各成一个切点 → 类体切成 3 段（1-40 / 41-80 / 81-120）
    assert len(parts) == 3
    assert "// line 40" in parts[0].text
    assert "// line 41" in parts[1].text
    assert "// line 40" not in parts[1].text
    assert "// line 81" in parts[2].text
    assert "// line 80" not in parts[2].text
    for part in parts:
        assert part.context_header.endswith("symbol: ns::Big")
        assert part.start_line == 1 and part.end_line == 120
    assert len({part.chunk_id for part in parts}) == 3


def test_ast_split_helper_without_cuts_returns_empty() -> None:
    lines = ["a", "b", "c"]
    assert _ast_split(lines, 1, 3, []) == []
    assert _ast_split(lines, 1, 3, [2]) == ["a", "b\nc"]


# ------------------------------------------------------------------ ANN


def test_exact_ann_search_delete_and_roundtrip(tmp_path: Path) -> None:
    index = ExactAnnIndex(dim=2)
    index.build([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]])
    assert [label for label, _ in index.search([1.0, 0.0], 2)] == [0, 2]

    index.mark_deleted(0)
    assert index.search([1.0, 0.0], 2)[0][0] == 2

    path = tmp_path / "ann.bin"
    index.save(path)
    loaded = ExactAnnIndex(dim=2)
    loaded.load(path)
    assert loaded.count == 3
    assert loaded.search([1.0, 0.0], 1)[0][0] == 2


def test_create_ann_falls_back_when_hnswlib_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("codingwiki.retrieval.ann._import_hnswlib", lambda: None)
    index = create_ann(dim=2)
    assert isinstance(index, ExactAnnIndex)
    assert not ann_available()
    assert load_ann(tmp_path / "missing.bin", dim=2) is None


def test_hnsw_roundtrip_when_available(tmp_path: Path) -> None:
    pytest.importorskip("hnswlib")
    index = create_ann(dim=2)
    index.build([[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]])
    assert index.search([1.0, 0.0], 1)[0][0] == 0

    path = tmp_path / "ann.bin"
    index.save(path)
    loaded = load_ann(path, dim=2)
    assert loaded is not None
    assert loaded.search([1.0, 0.0], 1)[0][0] == 0


def test_build_ann_without_vectors_is_none() -> None:
    assert build_ann([], dim=2) is None


def test_index_store_persists_ann_artifact(tmp_path: Path) -> None:
    store = FilesystemIndexStore("sample", tmp_path)
    chunks = [_chunk("c1", "alpha"), _chunk("c2", "beta")]
    vectors = [[1.0, 0.0], [0.0, 1.0]]
    index = ExactAnnIndex(dim=2)
    index.build(vectors)

    meta = store.save(chunks, vectors, "m", 2, 5, ann=index)
    assert meta.ann == AnnMeta(kind="exact", params={}, count=2)
    assert store.ann_path(meta.index_id).is_file()

    loaded = store.load_ann_for(meta)
    assert isinstance(loaded, ExactAnnIndex)
    assert [label for label, _ in loaded.search([1.0, 0.0], 1)] == [0]


def test_index_meta_without_ann_is_backward_compatible() -> None:
    meta = IndexMeta.model_validate(
        {
            "index_id": "i1",
            "repo_id": "r",
            "snapshot_id": "r@rev",
            "embedding_model": "m",
            "dim": 2,
            "chunk_count": 1,
            "vocab_size": 1,
        }
    )
    assert meta.ann is None


# ------------------------------------------------------------------ 检索接入


def test_ann_search_matches_exact_order() -> None:
    chunks = [_chunk(f"c{i}", f"item {i}") for i in range(20)]
    embedder = _FixedEmbedding()
    vectors = [[1.0, 0.01 * i] for i in range(20)]
    index = ExactAnnIndex(dim=2)
    index.build(vectors)

    exact = HybridSearcher(chunks, vectors, embedder)
    with_ann = HybridSearcher(chunks, vectors, embedder, ann=index)
    expected = [hit.chunk.chunk_id for hit in exact.search("query", top_k=10)]
    actual = [hit.chunk.chunk_id for hit in with_ann.search("query", top_k=10)]
    assert actual == expected


def test_ann_overfetch_retries_once_when_filters_exclude_top() -> None:
    chunks = [
        _chunk(f"c{i}", f"item {i}", module="target" if i >= 25 else "other") for i in range(30)
    ]
    embedder = _FixedEmbedding()
    vectors = [[1.0, 0.01 * i] for i in range(30)]
    index = _RecordingAnn(2)
    index.build(vectors)
    searcher = HybridSearcher(chunks, vectors, embedder, ann=index)

    hits = searcher.search(
        "query",
        top_k=3,
        per_channel=5,
        filters=SearchFilters(module="target"),
    )
    assert {hit.chunk.chunk_id for hit in hits} == {"c25", "c26", "c27"}
    # 第一次 overfetch ×4=20 全被过滤，第二次 ×8=40 覆盖全部
    assert index.calls == [20, 40]


def test_top_k_semantics_stay_within_filtered_space() -> None:
    chunks = [
        _chunk(f"c{i}", f"item {i}", module="target" if i >= 10 else "other") for i in range(20)
    ]
    embedder = _FixedEmbedding()
    vectors = [[1.0, 0.01 * i] for i in range(20)]
    searcher = HybridSearcher(chunks, vectors, embedder)

    hits = searcher.search("query", top_k=3, filters=SearchFilters(module="target"))
    assert len(hits) == 3
    assert all(hit.chunk.module == "target" for hit in hits)


# ------------------------------------------------------------------ 增量索引


def test_build_vectors_reuses_unchanged_chunks() -> None:
    chunks = [_chunk("c1", "alpha"), _chunk("c2", "beta")]
    first = _CountingEmbedding()
    vectors, stats = build_vectors(chunks, first)
    assert (stats.total, stats.reused, stats.reembedded) == (2, 0, 2)
    assert stats.full is True

    second = _CountingEmbedding()
    reused_vectors, reused = build_vectors(chunks, second, previous=(_meta(), chunks, vectors))
    assert (reused.reused, reused.reembedded) == (2, 0)
    assert reused.full is False
    assert second.batches == []
    assert reused_vectors == vectors


def test_build_vectors_reembeds_only_changed_chunk() -> None:
    chunks = [_chunk("c1", "alpha"), _chunk("c2", "beta")]
    vectors, _ = build_vectors(chunks, _CountingEmbedding())
    changed = [chunks[0], _chunk("c2", "beta changed")]
    embedder = _CountingEmbedding()

    new_vectors, stats = build_vectors(changed, embedder, previous=(_meta(), chunks, vectors))
    assert (stats.reused, stats.reembedded) == (1, 1)
    assert embedder.batches == [["标题\nbeta changed"]]
    assert new_vectors[0] == vectors[0]


def test_build_vectors_full_when_model_changes() -> None:
    chunks = [_chunk("c1", "alpha"), _chunk("c2", "beta")]
    vectors, _ = build_vectors(chunks, _CountingEmbedding())
    embedder = _CountingEmbedding()

    _, stats = build_vectors(chunks, embedder, previous=(_meta(model="other"), chunks, vectors))
    assert stats.full is True
    assert stats.reembedded == 2
    assert len(embedder.batches) == 1


def test_select_ann_reuses_previous_only_when_nothing_reembedded() -> None:
    chunks = [_chunk("c1", "alpha"), _chunk("c2", "beta")]
    vectors = [[1.0, 0.0], [0.0, 1.0]]
    all_reused = BuildStats(total=2, reused=2, reembedded=0, removed=0, full=False)
    previous = (_meta(), chunks, vectors)
    previous_ann = ExactAnnIndex(dim=2)
    previous_ann.build(vectors)

    assert (
        select_ann(
            chunks,
            vectors,
            dim=2,
            stats=all_reused,
            previous=previous,
            previous_ann=previous_ann,
        )
        is previous_ann
    )

    changed = BuildStats(total=2, reused=1, reembedded=1, removed=0, full=False)
    assert (
        select_ann(
            chunks,
            vectors,
            dim=2,
            stats=changed,
            previous=previous,
            previous_ann=previous_ann,
        )
        is not previous_ann
    )


def test_build_vectors_counts_removed_old_chunks() -> None:
    chunks = [_chunk("c1", "alpha"), _chunk("c2", "beta")]
    vectors, _ = build_vectors(chunks, _CountingEmbedding())

    _, stats = build_vectors([chunks[0]], _CountingEmbedding(), previous=(_meta(), chunks, vectors))
    assert stats.removed == 1
    assert stats.reused == 1
