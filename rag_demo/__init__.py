"""标准 RAG 流程演示：切片 -> Embedding -> 向量库 -> 召回 -> 重排 -> 生成。"""

from .pipeline import RAGPipeline
from .config import RAGConfig

__all__ = ["RAGPipeline", "RAGConfig"]
