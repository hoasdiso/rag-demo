"""轻量向量库：JSON 持久化 + 余弦相似度 Top-K 检索。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    chunk_index: int
    vector: list | dict      # TF-IDF 用稀疏 dict，bge 用 512 维稠密 list


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


def cosine_similarity(a, b) -> float:
    """向量已做 L2 归一化，点积即余弦相似度。稀疏和稠密两种表示都支持。"""
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) > len(b):
            a, b = b, a
        return sum(weight * b.get(token, 0.0) for token, weight in a.items())
    if isinstance(a, dict) or isinstance(b, dict):
        return 0.0
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


class VectorStore:
    def __init__(self) -> None:
        self.chunks: list[Chunk] = []

    def build(self, chunks: list[Chunk]) -> "VectorStore":
        self.chunks = chunks
        return self

    def search(self, query_vector: dict[str, float], top_k: int = 5) -> list[SearchResult]:
        scored = [SearchResult(chunk, cosine_similarity(query_vector, chunk.vector)) for chunk in self.chunks]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def save(self, path: Path, embedder_meta: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "embedder": embedder_meta,
            "chunks": [asdict(chunk) for chunk in self.chunks],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> tuple["VectorStore", dict]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        store = cls()
        store.chunks = [Chunk(**item) for item in payload.get("chunks", [])]
        # 兼容旧索引（v1 只有 idf）
        meta = payload.get("embedder") or {"idf": payload.get("idf", {})}
        return store, meta
