"""S42 查询理解与拒答 v2 测试（架构 §21）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from codingwiki.config.models import AppConfig
from codingwiki.domain.eval import GoldenSet
from codingwiki.domain.facts import FileFacts, RepoFacts, SymbolFact
from codingwiki.domain.rag import Chunk, QueryPlan, RefusalPolicy, SearchFilters
from codingwiki.eval import EvalHarness
from codingwiki.facts import FactIndex
from codingwiki.retrieval import HashEmbedding, HybridSearcher, QueryUnderstanding, SymbolDirectory
from codingwiki.retrieval.answer import AnswerPipeline


def _chunk(
    chunk_id: str,
    text: str,
    *,
    title: str = "",
    symbol: str = "",
    file: str = "a.c",
    module: str = "m",
    tier: str = "code",
    page_id: str = "",
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        source_type="code" if tier == "code" else "wiki",
        repo_id="r",
        snapshot_id="r@rev",
        file=file,
        symbol=symbol,
        module=module,
        title=title or chunk_id,
        text=text,
        start_line=1,
        end_line=5,
        trust_tier=tier,
        page_id=page_id,
    )


def _searcher(
    chunks: list[Chunk],
    *,
    min_vector_score: float | None = None,
    refusal_mode: str = "legacy",
    reranker: object | None = None,
) -> HybridSearcher:
    embedder = HashEmbedding()
    texts = [f"{c.title}\n{c.text}" for c in chunks]
    return HybridSearcher(
        chunks,
        embedder.embed(texts),
        embedder,
        reranker=reranker,  # type: ignore[arg-type]
        min_vector_score=min_vector_score,
        refusal_policy=RefusalPolicy(mode=refusal_mode),  # type: ignore[arg-type]
    )


class _FakeReranker:
    name = "fake-reranker"

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [0.9 for _ in texts]


# ---------------------------------------------------------------- 查询理解


def test_symbol_directory_is_case_insensitive_and_uses_last_segment() -> None:
    chunks = [_chunk("c1", "body", symbol="ns::ResidualBlock", file="m.py")]
    directory = SymbolDirectory(chunks)
    assert directory.find_symbols("residualblock") == ["residualblock"]
    assert directory.find_symbols("missing") == []


def test_analyze_returns_direct_symbols_for_identifier() -> None:
    chunks = [_chunk("c1", "body", symbol="ns::ResidualBlock", file="m.py")]
    plan = QueryUnderstanding(SymbolDirectory(chunks)).analyze("ResidualBlock 在哪")
    assert isinstance(plan, QueryPlan)
    assert plan.original == "ResidualBlock 在哪"
    assert plan.direct_symbols == ["residualblock"]
    assert "Residual Block 在哪" in plan.rewritten  # L2 驼峰拆词
    assert plan.expanded is False


def test_analyze_blank_query_is_empty_plan() -> None:
    plan = QueryUnderstanding(SymbolDirectory([])).analyze("   ")
    assert plan.original == ""
    assert plan.direct_symbols == []


def test_analyze_accepts_sole_lowercase_token_as_symbol() -> None:
    chunks = [_chunk("c1", "body", symbol="rng", file="rng.hpp")]
    plan = QueryUnderstanding(SymbolDirectory(chunks)).analyze("随机数生成 rng 模块在哪")
    assert plan.direct_symbols == ["rng"]


def test_analyze_ignores_plain_english_words_in_sentence() -> None:
    chunks = [_chunk("c1", "body", symbol="issue", file="issue.c")]
    plan = QueryUnderstanding(SymbolDirectory(chunks)).analyze("GitHub star 数和 issue 响应时间")
    assert plan.direct_symbols == []


def test_analyze_uses_file_name_with_sole_token_and_location_cue() -> None:
    chunks = [_chunk("c1", "body", file="src/bfc/bfc_compression.cpp")]
    plan = QueryUnderstanding(SymbolDirectory(chunks)).analyze("块浮点压缩 bfc 的实现在哪")
    assert plan.direct_symbols == []
    assert plan.file_names == ["bfc"]


def test_analyze_does_not_use_file_name_without_location_cue() -> None:
    chunks = [_chunk("c1", "body", file="src/nvlog/nvlog.cpp")]
    plan = QueryUnderstanding(SymbolDirectory(chunks)).analyze("nvlog 日志库的作者是谁")
    assert plan.direct_symbols == []
    assert plan.file_names == []


def test_l2_split_identifier_rewrite() -> None:
    plan = QueryUnderstanding(SymbolDirectory([])).analyze("ldpc_decoder 在哪")
    assert "ldpc decoder 在哪" in plan.rewritten


def test_l2_term_alias_rewrite() -> None:
    plan = QueryUnderstanding(SymbolDirectory([])).analyze(
        "PUSCH 信道估计", terms=["PUSCH=Physical Uplink Shared Channel"]
    )
    assert "PUSCH 信道估计 Physical Uplink Shared Channel" in plan.rewritten


def test_fact_index_find_symbols_matches_name_and_tail() -> None:
    facts = RepoFacts(
        snapshot_id="r@rev",
        repo_id="r",
        revision="rev",
        extractor_version="v1",
        files=[
            FileFacts(
                path="a.cpp",
                language="cpp",
                blob_sha256="x",
                symbols=[
                    SymbolFact(
                        symbol_id="a.cpp::ns::Foo@3",
                        name="Foo",
                        qualified_name="ns::Foo",
                        kind="function",
                        path="a.cpp",
                        line=3,
                        end_line=5,
                    )
                ],
            )
        ],
    )
    index = FactIndex(facts)
    assert [s.symbol_id for s in index.find_symbols("foo")] == ["a.cpp::ns::Foo@3"]
    assert [s.symbol_id for s in index.find_symbols("NS::FOO")] == ["a.cpp::ns::Foo@3"]
    assert index.find_symbols("foo", limit=0) == []


# ---------------------------------------------------------------- 检索融合


def test_symbol_direct_chunk_is_top1_and_flagged() -> None:
    chunks = [
        _chunk("c1", "完全无关的正文", title="别的东西", symbol="", file="x.c"),
        _chunk("c2", "abc", title="ResidualBlock", symbol="ResidualBlock", file="m.py"),
    ]
    hits = _searcher(chunks).search("ResidualBlock")
    assert hits[0].chunk.chunk_id == "c2"
    assert hits[0].direct_symbol is True
    assert all(not hit.direct_symbol for hit in hits if hit.chunk.chunk_id != "c2")


def test_symbol_direct_respects_filters() -> None:
    chunks = [
        _chunk("a", "body", symbol="ThingItem", file="a.c", module="a"),
        _chunk("b", "body", symbol="ThingItem", file="b.c", module="b"),
    ]
    hits = _searcher(chunks).search("ThingItem", filters=SearchFilters(module="b"))
    assert hits
    assert {hit.chunk.module for hit in hits} == {"b"}
    assert all(hit.direct_symbol for hit in hits)


def test_search_with_plan_reports_expansion() -> None:
    chunks = [
        _chunk("a", "shared body", title="prfkeyword"),
        _chunk("b", "prfkeyword target", title="beta"),
    ]
    searcher = _searcher(chunks)
    plain, plain_plan = searcher.search_with_plan("shared")
    assert plain_plan.expanded is False
    assert {hit.chunk.chunk_id for hit in plain} == {"a"}

    expanded, plan = searcher.search_with_plan("shared", expand=True)
    assert plan.expanded is True
    assert plan.rewritten
    assert {hit.chunk.chunk_id for hit in expanded} == {"a", "b"}


# ---------------------------------------------------------------- 拒答策略


def test_refusal_v2_refuses_when_all_signals_weak() -> None:
    chunks = [_chunk("c1", "shared body", title="shared")]
    searcher = _searcher(chunks, min_vector_score=0.99, refusal_mode="v2")
    hits, plan = searcher.search_with_plan("shared")
    assert searcher.is_refusal(hits[0], plan, hits) is True
    # legacy 哈希双条件：BM25 有命中 → 不拒答
    assert searcher.is_refusal(hits[0], plan, hits, mode="legacy") is False


def test_refusal_v2_symbol_hit_rescues() -> None:
    chunks = [_chunk("c1", "body", title="ResidualBlock", symbol="ResidualBlock")]
    searcher = _searcher(chunks, min_vector_score=0.99, refusal_mode="v2")
    hits, plan = searcher.search_with_plan("ResidualBlock")
    assert hits[0].direct_symbol is True
    assert searcher.is_refusal(hits[0], plan, hits) is False


def test_refusal_v2_file_name_rescues() -> None:
    chunks = [_chunk("c1", "bfc body", title="bfc", file="src/bfc/bfc_compression.cpp")]
    searcher = _searcher(chunks, min_vector_score=0.99, refusal_mode="v2")
    hits, plan = searcher.search_with_plan("bfc 的实现在哪")
    assert plan.file_names == ["bfc"]
    assert hits
    assert searcher.is_refusal(hits[0], plan, hits) is False


def test_refusal_v2_rerank_hit_rescues() -> None:
    chunks = [_chunk("c1", "shared body", title="shared")]
    searcher = _searcher(chunks, min_vector_score=0.99, refusal_mode="v2", reranker=_FakeReranker())
    hits, plan = searcher.search_with_plan("shared")
    assert hits[0].rerank_score == pytest.approx(0.9)
    assert searcher.is_refusal(hits[0], plan, hits) is False


def test_refusal_v2_refuses_unrelated_query() -> None:
    chunks = [_chunk("c1", "shared body", title="shared")]
    searcher = _searcher(chunks, min_vector_score=0.99, refusal_mode="v2")
    hits, plan = searcher.search_with_plan("zzzz")
    assert searcher.is_refusal(hits[0] if hits else None, plan, hits) is True


def test_default_policy_keeps_legacy_behavior() -> None:
    chunks = [_chunk("c1", "shared body", title="shared")]
    searcher = HybridSearcher(
        chunks,
        HashEmbedding().embed([c.embedding_text for c in chunks]),
        HashEmbedding(),
        min_vector_score=0.99,
    )
    hits, plan = searcher.search_with_plan("shared")
    assert searcher.refusal_mode == "legacy"
    assert searcher.is_refusal(hits[0], plan, hits) is False


# ---------------------------------------------------------------- 配置与评测


def test_config_refusal_defaults_and_override() -> None:
    base = {
        "config_version": "1.0",
        "embedding": {"backend": "hash", "dimension": 256},
    }
    default = AppConfig.model_validate(base)
    assert default.retrieval.refusal.mode == "v2"
    assert default.retrieval.refusal.rerank_min_score == pytest.approx(0.5)

    legacy = AppConfig.model_validate(
        {**base, "retrieval": {"refusal": {"mode": "legacy", "rerank_min_score": 0.3}}}
    )
    assert legacy.retrieval.refusal.mode == "legacy"
    assert legacy.retrieval.refusal.rerank_min_score == pytest.approx(0.3)


def test_eval_report_has_legacy_and_symbol_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODINGWIKI_HOME", str(tmp_path / ".cw"))
    chunks = [
        _chunk("c1", "ResidualBlock 实现", title="ResidualBlock", symbol="ResidualBlock"),
        _chunk("c2", "无关内容 xyzzy", title="misc", file="misc.txt"),
    ]
    searcher = _searcher(chunks)
    # 评测只依赖 pipeline.ask；构造最小可用实例（避免真实模型）
    from codingwiki.backends import MockBackend

    pipeline = AnswerPipeline(MockBackend(), searcher, base_dir=tmp_path / ".cw")
    harness = EvalHarness(
        searcher, chunks, pipeline, known_pages=set(), known_paths={"a.c", "misc.txt"}
    )
    golden = GoldenSet.model_validate(
        {
            "set_id": "t-v1",
            "repo_id": "r",
            "questions": [
                {"id": "Q1", "question": "ResidualBlock 在哪", "expect_any": ["a.c"]},
                {"id": "R1", "question": "zzzz", "expect_refused": True},
            ],
        }
    )
    report = harness.run(golden, top_k=3)
    assert report.refusal_mode == "legacy"
    assert report.identifier_total == 1
    assert report.identifier_top1 == 1
    assert report.symbol_top1_rate == pytest.approx(1.0)
    assert report.refusal_total == 1
    assert report.refusal_correct_legacy in {0, 1}
