"""混合检索（计划文档 10.5，架构文档 v1.5 §14.4 / §15.4 / §21）。

BM25 与向量各自取 Top N，RRF（k=60）融合；查询标识符精确命中加分；
同分按信任层级 T1 > T2 > T3。启用重排时，对融合后的候选池做 cross-encoder 重排。
搜索模式全程不调用生成模型。

S42：检索前先做查询理解（`QueryPlan`），L1 符号直达作为第三路参与 RRF；
拒答支持 legacy（单/双条件）与 v2（三信号 AND）两种策略。
"""

from __future__ import annotations

import math

from codingwiki.domain.rag import (
    TIER_ORDER,
    Chunk,
    QueryPlan,
    RefusalPolicy,
    SearchFilters,
    SearchHit,
)
from codingwiki.retrieval.ann import AnnIndex
from codingwiki.retrieval.bm25 import Bm25Index
from codingwiki.retrieval.embed import EmbeddingBackend, cosine
from codingwiki.retrieval.query import QueryUnderstanding, SymbolDirectory, build_direct_map
from codingwiki.retrieval.rerank import RerankerBackend
from codingwiki.retrieval.tokenize import identifiers

_RRF_K = 60
_EXACT_IDENTIFIER_BOOST = 0.05  # 查询标识符在块文本中原样出现（大小写敏感前已归一）
# 符号/事实名直达通道权重：让精确标识符候选在平局时占先，但不压过双通道强命中
_DIRECT_SYMBOL_WEIGHT = 2.0
# 无语义模型（哈希）时的噪声统计上限系数，见 min_vector_score()
_HASH_NOISE_MARGIN = 1.5
# 真实语义模型的标定拒答门槛（cosine 低于此值视为不相关）。
# S9-b 按 cuphy-v2 金标准集（56 问，bge-m3，27,640 块）实测分布标定：
# 拒答题 Top1 向量分上界 0.5907（R01，另有 1 道 hard 例 R05=0.665 不可分），
# 可答题下界 0.5740（Q23）——能同时拒掉 R01 且放过 Q06 的分隔区间为
# (0.5907, 0.5999)，取中点 0.595：拒答正确 15/16、可答题误拒 2/40（Q23/Q29）。
_DEFAULT_SEMANTIC_MIN_SCORE = 0.595
# 拒答 v2 的重排信号门槛（bge-reranker sigmoid 分）；S43 标定后写仓库配置
_DEFAULT_RERANK_MIN_SCORE = 0.5
# L3 伪相关反馈扩展的查询条数上限
_MAX_EXPANSIONS = 2


class HybridSearcher:
    """对已加载的索引做混合检索。"""

    def __init__(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        embedder: EmbeddingBackend,
        bm25: Bm25Index | None = None,
        *,
        reranker: RerankerBackend | None = None,
        rerank_pool: int = 20,
        min_vector_score: float | None = None,
        ann: AnnIndex | None = None,
        query_understanding: QueryUnderstanding | None = None,
        refusal_policy: RefusalPolicy | None = None,
        rerank_min_score: float = _DEFAULT_RERANK_MIN_SCORE,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 长度不一致")
        self._chunks = chunks
        self._vectors = vectors
        self._embedder = embedder
        self._reranker = reranker
        self._rerank_pool = max(1, rerank_pool)
        self._min_score_override = min_vector_score
        self._ann = ann
        # 构造默认 legacy：既有调用方行为不变；CLI/评测显式传 v2（架构 §21.4）
        self._policy = refusal_policy or RefusalPolicy(mode="legacy")
        self._rerank_min_score = rerank_min_score
        self._query = query_understanding or QueryUnderstanding(SymbolDirectory(chunks))
        # 符号/事实名直达候选：归一化词元 → 块下标（与 QueryUnderstanding 同口径）
        self._direct_chunks = build_direct_map(chunks)
        # 文本 = 上下文头 + 标题 + 正文（header 为空时与旧行为一致）
        texts = [c.embedding_text for c in chunks]
        self._bm25 = bm25 or Bm25Index(texts)
        self._texts_lower = [t.lower() for t in texts]

    @property
    def embedder_name(self) -> str:
        """嵌入模型全名（评测报告与索引元数据对账用）。"""
        return self._embedder.name

    @property
    def refusal_mode(self) -> str:
        return self._policy.mode

    def search(
        self,
        query: str,
        top_k: int = 10,
        per_channel: int = 50,
        filters: SearchFilters | None = None,
        *,
        plan: QueryPlan | None = None,
        expand: bool = False,
    ) -> list[SearchHit]:
        hits, _plan = self.search_with_plan(
            query, top_k, per_channel, filters, plan=plan, expand=expand
        )
        return hits

    def search_with_plan(
        self,
        query: str,
        top_k: int = 10,
        per_channel: int = 50,
        filters: SearchFilters | None = None,
        *,
        plan: QueryPlan | None = None,
        expand: bool = False,
    ) -> tuple[list[SearchHit], QueryPlan]:
        """检索并返回实际使用的 QueryPlan（拒答第三信号与评测复用）。"""
        plan = plan or self._query.analyze(query)
        if not query.strip() or not self._chunks:
            return [], plan

        # 范围过滤（§16.3-2）：在候选阶段就生效——BM25、向量、符号三路都只在
        # 允许的块里取 Top N，否则过滤会退化成「事后丢弃」。
        allowed: frozenset[int] | None = None
        if filters is not None and not filters.is_empty():
            allowed = frozenset(self._filter_indexes(filters))
            if not allowed:
                return [], plan

        hits = self._rank(plan, allowed, per_channel)
        if expand and hits:
            extra = self._expand(plan.original, hits)
            if extra:
                plan = plan.model_copy(
                    update={"rewritten": [*plan.rewritten, *extra], "expanded": True}
                )
                hits = self._rank(plan, allowed, per_channel)
        if self._reranker is None or not hits:
            return hits[:top_k], plan
        return self._rerank(plan.original, hits, top_k), plan

    # ---------------------------------------------------------------- 排序

    def _rank(
        self,
        plan: QueryPlan,
        allowed: frozenset[int] | None,
        per_channel: int,
    ) -> list[SearchHit]:
        queries = [plan.original, *plan.rewritten]
        bm25_scores, vector_scores = self._channel_scores(queries, per_channel, allowed)
        bm25_rank = _competition_ranks(_ordered(bm25_scores, per_channel))
        vector_rank = _competition_ranks(_ordered(vector_scores, per_channel))
        direct_rank = {
            index: rank for rank, index in enumerate(self._direct_indexes(plan, allowed), start=1)
        }
        vector_score = {idx: score for idx, score in _ordered(vector_scores, per_channel)}

        query_idents = {w.lower() for w in identifiers(plan.original)} | set(plan.direct_symbols)
        candidate_ids = set(bm25_rank) | set(vector_rank) | set(direct_rank)
        hits: list[SearchHit] = []
        for idx in candidate_ids:
            score = 0.0
            if idx in bm25_rank:
                score += 1.0 / (_RRF_K + bm25_rank[idx])
            if idx in vector_rank:
                score += 1.0 / (_RRF_K + vector_rank[idx])
            if idx in direct_rank:
                score += _DIRECT_SYMBOL_WEIGHT / (_RRF_K + direct_rank[idx])
            if query_idents and any(w in self._texts_lower[idx] for w in query_idents):
                score += _EXACT_IDENTIFIER_BOOST * sum(
                    1 for w in query_idents if w in self._texts_lower[idx]
                )
            hits.append(
                SearchHit(
                    chunk=self._chunks[idx],
                    score=score,
                    rrf_score=score,
                    bm25_rank=bm25_rank.get(idx, 0),
                    vector_rank=vector_rank.get(idx, 0),
                    vector_score=vector_score.get(idx, 0.0),
                    direct_symbol=idx in direct_rank,
                )
            )
        hits.sort(key=lambda h: (-h.score, TIER_ORDER.get(h.chunk.trust_tier, 9), h.chunk.chunk_id))
        return hits

    def _channel_scores(
        self,
        queries: list[str],
        per_channel: int,
        allowed: frozenset[int] | None,
    ) -> tuple[dict[int, float], dict[int, float]]:
        """多查询的 BM25/向量贡献：BM25 累加 Σ1/(k+rank)，向量取最大余弦。"""
        bm25_scores: dict[int, float] = {}
        for query in queries:
            raw = self._bm25.query(query, top_n=per_channel)
            if allowed is not None:
                raw = [(idx, score) for idx, score in raw if idx in allowed]
            for idx, rank in _competition_ranks(raw).items():
                bm25_scores[idx] = bm25_scores.get(idx, 0.0) + 1.0 / (_RRF_K + rank)

        vector_scores: dict[int, float] = {}
        for query in queries:
            query_vec = self._embedder.embed([query])[0]
            for idx, sim in self._vector_hits(query_vec, per_channel, allowed):
                if sim > vector_scores.get(idx, -1.0):
                    vector_scores[idx] = sim
        return bm25_scores, vector_scores

    def _direct_indexes(self, plan: QueryPlan, allowed: frozenset[int] | None) -> list[int]:
        """L1 符号/事实名直达候选（保持 plan.direct_symbols 顺序，受 allowed 约束）。"""
        indexes: list[int] = []
        for token in plan.direct_symbols:
            for idx in self._direct_chunks.get(token, []):
                if allowed is not None and idx not in allowed:
                    continue
                if idx not in indexes:
                    indexes.append(idx)
        return indexes

    def _expand(self, query: str, hits: list[SearchHit]) -> list[str]:
        """L3 首轮伪相关反馈：用 Top 命中标题补全查询，确定性、无模型调用。"""
        extra: list[str] = []
        for hit in hits[:_MAX_EXPANSIONS]:
            title = hit.chunk.title.strip()
            if not title:
                continue
            candidate = f"{query} {title}"
            if candidate not in extra and candidate != query:
                extra.append(candidate)
        return extra[:_MAX_EXPANSIONS]

    def _vector_hits(
        self,
        query_vec: list[float],
        per_channel: int,
        allowed: frozenset[int] | None,
    ) -> list[tuple[int, float]]:
        """向量路候选。ANN 下 filters 非空时 overfetch ×4，不足再 ×8 重试一轮（§20.5）。"""
        if self._ann is None:
            sims = [(i, cosine(query_vec, vec)) for i, vec in enumerate(self._vectors)]
            sims = [x for x in sims if x[1] > 0.0]
            sims.sort(key=lambda x: (-x[1], x[0]))
            if allowed is not None:
                sims = [x for x in sims if x[0] in allowed]
            return sims[:per_channel]

        factor = 1 if allowed is None else 4
        hits = self._ann_sims(query_vec, per_channel * factor, allowed)
        if allowed is not None and len(hits) < per_channel:
            hits = self._ann_sims(query_vec, per_channel * 8, allowed)
        return hits[:per_channel]

    def _ann_sims(
        self,
        query_vec: list[float],
        k: int,
        allowed: frozenset[int] | None,
    ) -> list[tuple[int, float]]:
        if self._ann is None:  # pragma: no cover - 由 _vector_hits 保证
            return []
        sims = [(idx, max(0.0, 1.0 - dist)) for idx, dist in self._ann.search(query_vec, k)]
        sims = [x for x in sims if x[1] > 0.0]
        sims.sort(key=lambda x: (-x[1], x[0]))
        if allowed is not None:
            sims = [x for x in sims if x[0] in allowed]
        return sims

    def _filter_indexes(self, filters: SearchFilters) -> list[int]:
        """按过滤条件算出允许参与检索的块下标；六个条件取交集。"""
        source_types = set(filters.source_types)
        trust_tiers = set(filters.trust_tiers)
        page_ids = set(filters.page_ids)
        matched: list[int] = []
        for idx, chunk in enumerate(self._chunks):
            if filters.module and chunk.module != filters.module:
                continue
            if filters.file_prefix and not chunk.file.startswith(filters.file_prefix):
                continue
            if source_types and chunk.source_type not in source_types:
                continue
            if trust_tiers and chunk.trust_tier not in trust_tiers:
                continue
            if filters.snapshot_id and chunk.snapshot_id != filters.snapshot_id:
                continue
            if page_ids and chunk.page_id not in page_ids:
                continue
            matched.append(idx)
        return matched

    def _rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
        """对融合后的候选池做 cross-encoder 重排；池外的结果不参与最终排序。"""
        reranker = self._reranker
        if reranker is None:  # pragma: no cover - 由 search() 保证
            return hits[:top_k]
        pool = hits[: max(self._rerank_pool, top_k)]
        scores = reranker.score(query, [hit.chunk.text for hit in pool]) if pool else []
        reranked = [
            hit.model_copy(update={"score": score, "rerank_score": score})
            for hit, score in zip(pool, scores, strict=True)
        ]
        reranked.sort(
            key=lambda h: (-h.score, TIER_ORDER.get(h.chunk.trust_tier, 9), h.chunk.chunk_id)
        )
        # 精确符号/事实名命中只置顶一个：保证标识符题 Top1 是直达块，
        # 同时不把其余直达候选全部压到重排结果之前（避免挤掉正确页面）。
        best_direct = next((index for index, hit in enumerate(reranked) if hit.direct_symbol), None)
        if best_direct is not None:
            reranked.insert(0, reranked.pop(best_direct))
        return reranked[:top_k]

    def min_vector_score(self, margin: float = _HASH_NOISE_MARGIN) -> float:
        """向量通道单独支撑结果的最低余弦（问答拒答门槛）。

        哈希嵌入无语义能力，无关文本的余弦是噪声：单次约 N(0, 1/√dim)，
        N 个切块取 max 后漂到 √(2·ln N)/√dim（3 万块、dim=256 时约 0.28）。
        固定阈值不可能跨规模有效，故按当前索引规模计算并留 margin。
        真实语义模型下相似度由语义决定，改用标定值（架构文档 v0.6 15.5）。
        """
        if self._min_score_override is not None:
            return self._min_score_override
        if not self._embedder.name.startswith("hash-embed"):
            return _DEFAULT_SEMANTIC_MIN_SCORE
        n = max(len(self._chunks), 2)
        noise_max = math.sqrt(2.0 * math.log(n)) / math.sqrt(self._embedder.dim)
        return margin * noise_max

    def is_refusal(
        self,
        top: SearchHit | None,
        plan: QueryPlan | None = None,
        hits: list[SearchHit] | None = None,
        mode: str | None = None,
    ) -> bool:
        """Top1 命中是否不足以支撑回答（S42 §21.4）。

        legacy：哈希双条件（BM25 无命中且向量低于噪声门槛）/ 语义单条件。
        v2：三信号 AND——向量弱、重排弱、符号直达无命中；任一强命中即救回。
        未启用重排时重排信号视为成立（没有“重排强命中”可救回）。
        """
        if top is None:
            return True
        policy = mode or self._policy.mode
        if policy == "legacy":
            if self._embedder.name.startswith("hash-embed"):
                return top.bm25_rank == 0 and top.vector_score < self.min_vector_score()
            return top.vector_score < self.min_vector_score()

        vector_weak = top.vector_score < self.min_vector_score()
        rerank_weak = self._reranker is None or top.rerank_score < self._rerank_min_score
        symbol_hit = bool(plan and plan.file_names) or any(
            hit.direct_symbol for hit in (hits if hits is not None else [top])
        )
        return vector_weak and rerank_weak and not symbol_hit


def _ordered(scores: dict[int, float], limit: int) -> list[tuple[int, float]]:
    """按分数降序、下标升序取前 limit（稳定）。"""
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]


def _competition_ranks(hits: list[tuple[int, float]]) -> dict[int, int]:
    """竞赛排名：同分同 rank。否则相同内容的块会因列表顺序拿不同 rank，层级破平失效。"""
    ranks: dict[int, int] = {}
    rank = 0
    prev_score: float | None = None
    for position, (idx, score) in enumerate(hits, start=1):
        if prev_score is None or score < prev_score:
            rank = position
            prev_score = score
        ranks[idx] = rank
    return ranks


__all__ = ["HybridSearcher"]
