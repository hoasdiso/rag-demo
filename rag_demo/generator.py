"""生成：优先真实 LLM（OpenAI 兼容接口），无密钥时自动使用抽取式生成。"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from .config import RAGConfig
from .embedding import tokenize
from .rerank import RerankResult

_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;])|\n+")
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")


@dataclass
class GenerationOutput:
    answer: str
    backend: str
    citations: list[str]


class ExtractiveGenerator:
    """从召回片段中挑出最相关的原句，避免编造，适合离线 demo。"""

    def __init__(self, idf: dict[str, float], max_sentences: int = 3) -> None:
        self.idf = idf
        self.max_sentences = max_sentences

    def _score_sentence(self, query: str, sentence: str, rank: int, total: int) -> float:
        q_tokens = set(tokenize(query))
        c_tokens = set(tokenize(sentence))
        q_weight = sum(self.idf.get(t, 1.0) for t in q_tokens) or 1.0
        overlap = sum(self.idf.get(t, 1.0) for t in q_tokens if t in c_tokens) / q_weight

        q_numbers = set(_NUMBER_RE.findall(query))
        c_numbers = set(_NUMBER_RE.findall(sentence))
        number_bonus = len(q_numbers & c_numbers) / len(q_numbers) if q_numbers else 0.0

        if overlap < 0.12 and number_bonus <= 0:
            return -1.0
        rank_bonus = 1.0 - rank / max(1, total)
        return 0.70 * overlap + 0.20 * number_bonus + 0.10 * rank_bonus

    def generate(self, query: str, reranked: list[RerankResult]) -> GenerationOutput:
        candidates: list[tuple[float, int, str]] = []
        top_score = reranked[0].score if reranked else 0.0
        min_score = max(0.05, 0.75 * top_score)
        for rank, item in enumerate(reranked):
            if item.score < min_score:
                continue
            for sentence in _SENTENCE_SPLIT.split(item.chunk.text):
                sentence = sentence.strip()
                if len(sentence) < 4 or re.match(r"^#{1,6}\s", sentence):
                    continue
                score = self._score_sentence(query, sentence, rank, len(reranked))
                if score < 0:
                    continue
                candidates.append((score, rank, sentence))

        candidates.sort(key=lambda x: x[0], reverse=True)

        selected: list[tuple[int, str]] = []
        seen: set[str] = set()
        best_sentence_score = candidates[0][0] if candidates else 0.0
        for score, rank, sentence in candidates:
            if score < 0.8 * best_sentence_score:
                continue
            if sentence in seen:
                continue
            seen.add(sentence)
            selected.append((rank, sentence))
            if len(selected) >= self.max_sentences:
                break

        if not selected and reranked:
            selected = [(0, reranked[0].chunk.text.split("\n")[0])]

        parts = [f"{sentence}【{rank + 1}】" for rank, sentence in selected]
        answer = "根据检索到的文档：" + " ".join(parts) if parts else "文档中未找到相关信息。"

        citations = [
            f"[{i + 1}] {item.chunk.id} | {item.chunk.source} | 重排分 {item.score:.3f}"
            for i, item in enumerate(reranked)
        ]
        return GenerationOutput(answer=answer, backend="extractive", citations=citations)


class LLMGenerator:
    """调用 OpenAI 兼容的 /chat/completions 接口。"""

    def __init__(self, config: RAGConfig, fallback: ExtractiveGenerator) -> None:
        self.config = config
        self.fallback = fallback

    def generate(self, query: str, reranked: list[RerankResult]) -> GenerationOutput:
        context = "\n\n".join(
            f"[{i + 1}] 来源：{item.chunk.source}（片段 {item.chunk.id}）\n{item.chunk.text}"
            for i, item in enumerate(reranked)
        )
        prompt = (
            "你是一个严谨的知识库助手。只能依据下面的参考片段回答问题；"
            "不要编造片段中没有的信息。回答末尾用 [编号] 标注依据。\n\n"
            f"参考片段：\n{context}\n\n用户问题：{query}"
        )
        payload = {
            "model": self.config.llm_model,
            "messages": [
                {"role": "system", "content": "你是基于给定文档回答问题的助手。"},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        request = urllib.request.Request(
            f"{self.config.llm_base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.config.llm_api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = json.loads(response.read().decode("utf-8"))
            answer = body["choices"][0]["message"]["content"].strip()
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as exc:
            output = self.fallback.generate(query, reranked)
            output.answer = f"[LLM 调用失败，已降级抽取式回答：{exc}]\n{output.answer}"
            return output

        citations = [
            f"[{i + 1}] {item.chunk.id} | {item.chunk.source} | 重排分 {item.score:.3f}"
            for i, item in enumerate(reranked)
        ]
        return GenerationOutput(answer=answer, backend="llm", citations=citations)


def build_generator(config: RAGConfig, idf: dict[str, float]):
    extractive = ExtractiveGenerator(idf)
    if config.llm_api_key:
        return LLMGenerator(config, extractive)
    return extractive
