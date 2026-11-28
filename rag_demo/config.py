"""配置：全部可通过环境变量覆盖，方便演示时切换真实模型。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class RAGConfig:
    data_dir: Path = ROOT / "data" / "docs"
    index_path: Path = ROOT / "index" / "store.json"

    chunk_size: int = 90
    chunk_overlap: int = 20
    top_k: int = 5
    rerank_top_n: int = 3

    # heuristic（离线默认） | neural（sentence-transformers） | bge（fastembed，推荐）
    reranker: str = "heuristic"

    # auto：装了 fastembed 就用 bge 稠密向量，否则退回 TF-IDF；也可强制 tfidf / bge
    embedder: str = "auto"
    embed_model: str = "BAAI/bge-small-zh-v1.5"
    model_cache_dir: str | None = None

    # 可选：填入 OpenAI 兼容接口后，生成阶段改用真实 LLM；否则使用抽取式生成
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    @classmethod
    def from_env(cls) -> "RAGConfig":
        return cls(
            data_dir=Path(os.getenv("RAG_DATA_DIR", str(ROOT / "data" / "docs"))),
            index_path=Path(os.getenv("RAG_INDEX_PATH", str(ROOT / "index" / "store.json"))),
            chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "90")),
            chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "20")),
            top_k=int(os.getenv("RAG_TOP_K", "5")),
            rerank_top_n=int(os.getenv("RAG_RERANK_TOP_N", "3")),
            reranker=os.getenv("RAG_RERANKER", "heuristic"),
            embedder=os.getenv("RAG_EMBEDDER", "auto"),
            embed_model=os.getenv("RAG_EMBED_MODEL", "BAAI/bge-small-zh-v1.5"),
            model_cache_dir=os.getenv("RAG_MODEL_CACHE") or None,
            llm_api_key=os.getenv("RAG_LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
            llm_base_url=os.getenv("RAG_LLM_BASE_URL", "https://api.openai.com/v1"),
            llm_model=os.getenv("RAG_LLM_MODEL", "gpt-4o-mini"),
        )
