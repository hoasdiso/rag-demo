"""端到端 RAG 流水线：切片 -> Embedding -> 入库 -> 召回 -> 重排 -> 生成。"""

from __future__ import annotations

from dataclasses import dataclass, field

from .chunking import split_text
from .config import RAGConfig
from .embedding import build_embedder, embedder_from_dict
from .generator import GenerationOutput, build_generator
from .rerank import RerankResult, build_reranker
from .vectorstore import Chunk, SearchResult, VectorStore

_SUPPORTED_SUFFIXES = {".md", ".txt"}


@dataclass
class Answer:
    question: str
    text: str
    backend: str
    citations: list[str] = field(default_factory=list)
    trace: dict = field(default_factory=dict)


class RAGPipeline:
    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig.from_env()
        self.embedder = None
        self.store: VectorStore | None = None
        self.reranker = None
        self.generator = None

    def _configure_stages(self) -> None:
        assert self.embedder is not None
        idf = self.embedder.idf
        self.reranker = build_reranker(
            self.config.reranker, idf, cache_dir=self.config.model_cache_dir
        )
        self.generator = build_generator(self.config, idf)

    @staticmethod
    def _log(message: str, verbose: bool) -> None:
        if verbose:
            print(message)

    def build_index(self, verbose: bool = True) -> int:
        files = sorted(
            path
            for path in self.config.data_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in _SUPPORTED_SUFFIXES
        )
        if not files:
            raise FileNotFoundError(f"文档目录为空：{self.config.data_dir}")

        raw: list[tuple[str, int, str]] = []
        for path in files:
            source = path.relative_to(self.config.data_dir).as_posix()
            text = path.read_text(encoding="utf-8")
            for chunk_index, piece in enumerate(
                split_text(text, self.config.chunk_size, self.config.chunk_overlap)
            ):
                raw.append((source, chunk_index, piece))

        self._log(f"[1/3] 切片完成：{len(files)} 个文档 -> {len(raw)} 个片段", verbose)

        self.embedder = build_embedder(
            self.config.embedder, cache_dir=self.config.model_cache_dir
        ).fit([item[2] for item in raw])
        if getattr(self.embedder, "kind", "") == "bge":
            self._log(
                f"[2/3] Embedding 完成：{self.embedder.model_name} 稠密向量 {self.embedder.dim} 维",
                verbose,
            )
        else:
            self._log(f"[2/3] Embedding 完成：TF-IDF 稀疏向量，词表 {len(self.embedder.idf)}", verbose)

        chunks = [
            Chunk(
                id=f"{idx:03d}",
                text=piece,
                source=source,
                chunk_index=chunk_index,
                vector=self.embedder.embed(piece),
            )
            for idx, (source, chunk_index, piece) in enumerate(raw)
        ]
        self.store = VectorStore().build(chunks)
        self.store.save(self.config.index_path, self.embedder.to_dict())
        self._configure_stages()
        self._log(f"[3/3] 向量库已写入：{self.config.index_path}", verbose)
        return len(chunks)

    def load_index(self) -> None:
        store, meta = VectorStore.load(self.config.index_path)
        self.store = store
        self.embedder = embedder_from_dict(meta, cache_dir=self.config.model_cache_dir)
        self._configure_stages()

    def ensure_index(self, rebuild: bool = False, verbose: bool = True) -> None:
        if not rebuild and self.config.index_path.exists():
            self.load_index()
            self._log(f"已加载向量库：{self.config.index_path}（{len(self.store.chunks)} 个片段）", verbose)
        else:
            self.build_index(verbose=verbose)

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        rerank_top_n: int | None = None,
        verbose: bool = True,
    ) -> Answer:
        if self.store is None or self.embedder is None:
            self.ensure_index(verbose=verbose)
        assert self.store is not None and self.embedder is not None
        assert self.reranker is not None and self.generator is not None

        top_k = top_k or self.config.top_k
        rerank_top_n = rerank_top_n or self.config.rerank_top_n
        rerank_top_n = min(rerank_top_n, top_k)

        self._log(f"\n用户问题：{question}", verbose)
        self._log("步骤 1：问题 Embedding -> 查询向量", verbose)
        query_vector = self.embedder.embed(question)

        self._log(f"步骤 2：向量库召回 Top-{top_k}（余弦相似度）", verbose)
        recall: list[SearchResult] = self.store.search(query_vector, top_k)
        for i, item in enumerate(recall, 1):
            self._log(f"  召回 [{i}] {item.chunk.id} {item.score:.3f} | {item.chunk.source}", verbose)

        self._log(f"步骤 3：重排召回结果 -> Top-{rerank_top_n}", verbose)
        reranked: list[RerankResult] = self.reranker.rerank(question, recall, rerank_top_n)
        for i, item in enumerate(reranked, 1):
            self._log(f"  重排 [{i}] {item.chunk.id} {item.score:.3f}（召回 {item.retrieval_score:.3f}）", verbose)

        self._log("步骤 4：问题 + 重排片段 -> 大模型生成", verbose)
        output: GenerationOutput = self.generator.generate(question, reranked)

        return Answer(
            question=question,
            text=output.answer,
            backend=output.backend,
            citations=output.citations,
            trace={
                "chunk_count": len(self.store.chunks),
                "recall": [
                    {"id": item.chunk.id, "source": item.chunk.source, "score": round(item.score, 4)}
                    for item in recall
                ],
                "reranked": [
                    {
                        "id": item.chunk.id,
                        "source": item.chunk.source,
                        "score": round(item.score, 4),
                        "features": item.features,
                    }
                    for item in reranked
                ],
            },
        )
