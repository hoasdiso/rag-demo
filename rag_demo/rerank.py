"""重排：默认离线启发式 cross-encoder 风格打分；可选真实 CrossEncoder。"""

from __future__ import annotations

import os
import re

from dataclasses import dataclass

from .embedding import tokenize
from .vectorstore import Chunk, SearchResult

_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class RerankResult:
    chunk: Chunk
    retrieval_score: float
    score: float
    features: dict[str, float]


class BaseReranker:
    def rerank(self, query: str, results: list[SearchResult], top_n: int) -> list[RerankResult]:
        raise NotImplementedError


class HeuristicReranker(BaseReranker):
    """把 query 与 chunk 拼在一起做联合特征打分，模拟 cross-encoder 的精排步骤。"""

    def __init__(self, idf: dict[str, float]) -> None:
        self.idf = idf

    def _weight(self, token: str) -> float:
        return self.idf.get(token, 1.0)

    def rerank(self, query: str, results: list[SearchResult], top_n: int) -> list[RerankResult]:
        q_tokens = set(tokenize(query))
        q_bigrams = {t for t in q_tokens if len(t) == 2}
        q_numbers = set(_NUMBER_RE.findall(query))
        q_weight = sum(self._weight(t) for t in q_tokens) or 1.0
        q_bigram_weight = sum(self._weight(t) for t in q_bigrams) or 1.0

        reranked: list[RerankResult] = []
        for result in results:
            chunk = result.chunk
            c_tokens = set(tokenize(chunk.text))
            c_numbers = set(_NUMBER_RE.findall(chunk.text))

            unigram_recall = (
                sum(self._weight(t) for t in q_tokens if t in c_tokens) / q_weight
            )
            bigram_recall = (
                sum(self._weight(t) for t in q_bigrams if t in c_tokens) / q_bigram_weight
            )
            phrase_bonus = 1.0 if query.strip() in chunk.text else 0.0
            number_recall = (
                len(q_numbers & c_numbers) / len(q_numbers) if q_numbers else 0.0
            )

            joint_score = (
                0.50 * unigram_recall
                + 0.20 * bigram_recall
                + 0.15 * phrase_bonus
                + 0.15 * number_recall
            )
            # 保留少量向量召回分，避免离线启发式在短查询上过度波动
            final_score = 0.75 * joint_score + 0.25 * result.score

            reranked.append(
                RerankResult(
                    chunk=chunk,
                    retrieval_score=result.score,
                    score=final_score,
                    features={
                        "unigram_recall": round(unigram_recall, 3),
                        "bigram_recall": round(bigram_recall, 3),
                        "phrase_bonus": phrase_bonus,
                        "number_recall": round(number_recall, 3),
                    },
                )
            )

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_n]


class NeuralReranker(BaseReranker):
    """可选：使用 sentence-transformers 的真实 CrossEncoder 做精排。"""

    def __init__(
        self,
        model_name: str | None = None,
    ) -> None:
        from sentence_transformers import CrossEncoder  # type: ignore

        self.model_name = model_name or os.getenv(
            "RAG_NEURAL_RERANKER_MODEL", "maidalun1020/bce-reranker-base_v1"
        )
        self.model = CrossEncoder(self.model_name)

    def rerank(self, query: str, results: list[SearchResult], top_n: int) -> list[RerankResult]:
        pairs = [[query, result.chunk.text] for result in results]
        raw_scores = self.model.predict(pairs)
        reranked = [
            RerankResult(
                chunk=result.chunk,
                retrieval_score=result.score,
                score=float(score),
                features={"cross_encoder": round(float(score), 4)},
            )
            for result, score in zip(results, raw_scores)
        ]
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_n]


class FastEmbedReranker(BaseReranker):
    """可选：用 fastembed 的 ONNX cross-encoder 做真精排，无需 torch。"""

    def __init__(self, model_name: str | None = None, cache_dir: str | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name or os.getenv(
            "RAG_RERANK_MODEL", "BAAI/bge-reranker-base"
        )
        self.model = TextCrossEncoder(model_name=self.model_name, cache_dir=cache_dir)

    def rerank(self, query: str, results: list[SearchResult], top_n: int) -> list[RerankResult]:
        if not results:
            return []
        pairs = [result.chunk.text for result in results]
        raw_scores = [float(x) for x in self.model.rerank(query, pairs)]
        reranked = [
            RerankResult(
                chunk=result.chunk,
                retrieval_score=result.score,
                score=score,
                features={"cross_encoder": round(score, 4)},
            )
            for result, score in zip(results, raw_scores)
        ]
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_n]


def build_reranker(mode: str, idf: dict[str, float], cache_dir: str | None = None) -> BaseReranker:
    if mode == "bge":
        try:
            return FastEmbedReranker(cache_dir=cache_dir)
        except Exception as exc:  # 缺依赖或模型下载失败时自动降级
            print(f"[rerank] fastembed 重排不可用（{exc}），已回退到离线启发式重排器。")
    if mode == "neural":
        try:
            return NeuralReranker()
        except Exception as exc:  # 缺依赖或模型下载失败时自动降级
            print(f"[rerank] 神经重排不可用（{exc}），已回退到离线启发式重排器。")
    return HeuristicReranker(idf)
