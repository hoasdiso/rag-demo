"""离线可用的 Embedding：字符 n-gram + 词 TF-IDF，稀疏向量存储。

接口与真实 embedding 模型一致：fit(corpus) -> embed(text) -> dict[token, weight]。
配置 OPENAI 兼容 embedding 接口时可替换此类，pipeline 其余部分无需改动。
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in _WORD_RE.findall(text.lower()):
        tokens.append(word)
    for run in _CJK_RUN_RE.findall(text):
        tokens.extend(run)
        tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


@dataclass
class TfidfEmbedder:
    """可持久化的 TF-IDF 向量化器。"""

    idf: dict[str, float] = field(default_factory=dict)
    _fitted: bool = False

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        df: Counter[str] = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        n = max(1, len(texts))
        self.idf = {token: math.log((1 + n) / (1 + freq)) + 1.0 for token, freq in df.items()}
        self._fitted = True
        return self

    def embed(self, text: str) -> dict[str, float]:
        if not self._fitted:
            raise RuntimeError("Embedder 尚未 fit，请先构建索引或加载 idf")
        counts = Counter(tokenize(text))
        vector = {
            token: (1.0 + math.log(tf)) * self.idf[token]
            for token, tf in counts.items()
            if token in self.idf
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm > 0:
            vector = {key: value / norm for key, value in vector.items()}
        return vector

    def to_dict(self) -> dict:
        return {"idf": self.idf}

    @classmethod
    def from_dict(cls, data: dict) -> "TfidfEmbedder":
        return cls(idf=data.get("idf", {}), _fitted=True)


class BgeEmbedder:
    """真实语义向量：bge-small-zh-v1.5（fastembed 的 ONNX 版本，不需要 torch）。

    接口与 TfidfEmbedder 保持一致（fit / embed），区别是输出 512 维稠密向量。
    同时保留一份 TF-IDF 词表，供启发式重排器做特征使用，切换向量化不影响重排。
    """

    kind = "bge"

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5", cache_dir: str | None = None) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self.dim = len(next(iter(self.model.embed(["初始化"]))))
        self.idf: dict[str, float] = {}

    def fit(self, texts: list[str]) -> "BgeEmbedder":
        self.idf = TfidfEmbedder().fit(texts).idf
        return self

    def embed(self, text: str) -> list[float]:
        return [float(x) for x in next(iter(self.model.embed([text])))]

    def to_dict(self) -> dict:
        return {"kind": "bge", "model": self.model_name, "dim": self.dim, "idf": self.idf}

    @classmethod
    def from_dict(cls, data: dict, cache_dir: str | None = None) -> "BgeEmbedder":
        obj = cls(model_name=data.get("model", "BAAI/bge-small-zh-v1.5"), cache_dir=cache_dir)
        obj.idf = data.get("idf", {})
        return obj


def build_embedder(backend: str = "auto", cache_dir: str | None = None):
    """auto: 装了 fastembed 就用 bge，否则退回 TF-IDF；也可强制 tfidf / bge。"""
    if backend in ("bge", "auto"):
        try:
            return BgeEmbedder(cache_dir=cache_dir)
        except Exception as exc:
            if backend == "bge":
                raise
            print(f"[embedding] 未启用 bge（{exc}），回退到 TF-IDF 向量化。")
    return TfidfEmbedder()


def embedder_from_dict(data: dict, cache_dir: str | None = None):
    if data.get("kind") == "bge":
        return BgeEmbedder.from_dict(data, cache_dir=cache_dir)
    return TfidfEmbedder.from_dict(data)
