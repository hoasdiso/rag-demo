# 标准 RAG 流程 Demo

零第三方依赖、开箱即用的 RAG 最小实现。完整覆盖你描述的流程：

```text
目标文档
  -> 切片（chunking.py）
  -> Embedding（embedding.py，文本片段 -> 向量）
  -> 向量数据库（vectorstore.py，向量 + 原始文本持久化）
  -> 召回（问题 Embedding -> 余弦相似度 Top-K）
  -> 重排（rerank.py，cross-encoder 风格精排）
  -> 生成（generator.py，问题 + 重排片段 -> 大模型/抽取式答案）
```

## 快速开始

```bash
cd C:/Users/28987/WorkBuddy/2026-11-28-15-05-56/rag_demo

python run_demo.py init                     # 构建索引
python run_demo.py demo                     # 跑内置示例问答
python run_demo.py ask "一线城市住宿费能报多少？"
python run_demo.py ask "v2.4 修复了什么" --rebuild
python run_demo.py stats
```

首次运行会把 `data/docs/` 下的 `.md`/`.txt` 切片并写入 `index/store.json`。

## 目录结构

```text
rag_demo/
├── data/docs/              # 目标文档（换成你自己的文档即可）
├── index/store.json        # 向量库：向量 + 原始文本 + idf
├── rag_demo/
│   ├── config.py           # 配置，支持环境变量
│   ├── chunking.py         # 步骤 1：文档切片
│   ├── embedding.py        # 步骤 2：Embedding
│   ├── vectorstore.py      # 步骤 3：向量库与相似度检索
│   ├── rerank.py           # 步骤 4：召回 + 步骤 5：重排
│   ├── generator.py        # 步骤 6：生成
│   ├── pipeline.py         # 端到端编排
│   └── cli.py              # 命令行
└── run_demo.py
```

## 当前 demo 用的是什么

| 阶段 | 默认实现 | 如何替换为真实模型 |
| --- | --- | --- |
| 切片 | 段落/句子 + 字符窗口重叠 | 改 `chunking.py`，可接 LangChain RecursiveCharacterTextSplitter |
| Embedding | 字符 n-gram + 词 TF-IDF 稀疏向量，L2 归一化 | 改 `embedding.py` 的 `embed()`，接 OpenAI/BGE 等 embedding |
| 向量库 | JSON 持久化 + 余弦相似度 Top-K | 改 `vectorstore.py`，接 Milvus/Qdrant/Chroma/FAISS |
| 召回 | 查询向量 -> 向量库 Top-K | 无需改动，已在 `pipeline.ask()` |
| 重排 | 离线启发式联合打分（模拟 cross-encoder） | `RAG_RERANKER=neural`，需 `pip install sentence-transformers` |
| 生成 | 抽取式（无密钥时不编造） | 设置 `RAG_LLM_API_KEY` 等环境变量，走 OpenAI 兼容接口 |

## 可选：接真实模型

神经重排（需联网下载模型）：

```bash
pip install sentence-transformers
export RAG_RERANKER=neural
export RAG_NEURAL_RERANKER_MODEL=maidalun1020/bce-reranker-base_v1
python run_demo.py ask "一线城市住宿费能报多少" --rebuild
```

真实 LLM 生成（OpenAI 兼容接口，支持 DeepSeek/通义/智谱等）：

```bash
export RAG_LLM_API_KEY=sk-xxxx
export RAG_LLM_BASE_URL=https://api.deepseek.com/v1
export RAG_LLM_MODEL=deepseek-chat
python run_demo.py ask "v2.4 修复了什么问题"
```

未设置密钥时自动使用抽取式生成，回答只来自文档原句，不会胡编。

## 可选：换成真实向量与真实 cross-encoder（推荐）

项目内置了 bge 的接入，装好 `fastembed` 后设置环境变量即可，不用改代码：

```bash
pip install fastembed

# Windows PowerShell 用 $env:XXX="..." ；首次必须 --rebuild，因为向量维度变了
set RAG_EMBEDDER=bge
set RAG_RERANKER=bge
python run_demo.py ask "一线城市住宿费能报多少" --rebuild
```

| 变量 | 取值 | 说明 |
| --- | --- | --- |
| `RAG_EMBEDDER` | auto / tfidf / bge | 默认 auto：装了 fastembed 就用 bge，否则回退 TF-IDF |
| `RAG_RERANKER` | heuristic / bge / neural | bge 走 fastembed 的 ONNX cross-encoder |
| `RAG_MODEL_CACHE` | 目录 | 模型缓存位置，换机器时指过去可免下载 |
| `RAG_INDEX_PATH` | 文件 | 索引路径，可与默认索引并存 |

实测对比（同一批文档，同一个问题「一线城市出差住宿费每晚最多能报多少？」）：

| 阶段 | TF-IDF 版 | bge 版 |
| --- | --- | --- |
| 向量维度 | 559（词表大小） | 512（语义向量） |
| 召回第一名 | 0.579 | 0.828 |
| 重排第一名 | 0.528（启发式） | 6.785（cross-encoder 真实打分） |

不装 fastembed 时一切照旧，零依赖的默认体验不受影响。

## 输出示例

运行 `python run_demo.py ask "一线城市出差住宿费每晚最多能报多少？"` 时，终端会逐步打印：

```text
[1/3] 切片完成：3 个文档 -> 10 个片段
[2/3] Embedding 完成：词表 559 维
[3/3] 向量库已写入：.../index/store.json
用户问题：...
步骤 1：问题 Embedding -> 查询向量
步骤 2：向量库召回 Top-5（余弦相似度）
步骤 3：重排召回结果 -> Top-3
步骤 4：问题 + 重排片段 -> 大模型生成
```

回答部分会同时给出生成结果和 `[编号] 片段ID | 来源文档` 引用，方便核对。
