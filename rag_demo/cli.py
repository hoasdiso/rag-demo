"""命令行入口。"""

from __future__ import annotations

import argparse
import json

from .config import RAGConfig
from .pipeline import RAGPipeline

SAMPLE_QUESTIONS = [
    "一线城市出差住宿费每晚最多能报多少？",
    "v2.4 版本修复了什么问题？",
    "忘记密码的验证码多久有效？",
    "电子发票多久会发送到邮箱？",
]


def _print_answer(answer) -> None:
    print("\n" + "=" * 64)
    print(f"回答（生成后端：{answer.backend}）")
    print("-" * 64)
    print(answer.text)
    print("\n引用来源：")
    for citation in answer.citations:
        print(f"  {citation}")
    print("=" * 64)


def main() -> None:
    parser = argparse.ArgumentParser(description="标准 RAG 流程 Demo")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init", help="构建/重建向量索引")
    ask_parser = sub.add_parser("ask", help="单次问答")
    ask_parser.add_argument("question", nargs="+", help="问题文本")
    ask_parser.add_argument("--rebuild", action="store_true", help="强制重建索引")

    demo_parser = sub.add_parser("demo", help="运行内置示例问答")
    demo_parser.add_argument("--rebuild", action="store_true", help="强制重建索引")
    sub.add_parser("stats", help="查看索引状态")

    args = parser.parse_args()
    config = RAGConfig.from_env()
    pipeline = RAGPipeline(config)

    if args.command == "init":
        count = pipeline.build_index()
        print(f"索引构建完成：{count} 个片段 -> {config.index_path}")
        return

    if args.command == "stats":
        pipeline.ensure_index(verbose=False)
        print(json.dumps({"index_path": str(config.index_path), "chunks": len(pipeline.store.chunks)}, ensure_ascii=False, indent=2))
        return

    if args.command == "ask":
        pipeline.ensure_index(rebuild=args.rebuild)
        answer = pipeline.ask(" ".join(args.question))
        _print_answer(answer)
        return

    if args.command == "demo":
        pipeline.ensure_index(rebuild=args.rebuild)
        for question in SAMPLE_QUESTIONS:
            answer = pipeline.ask(question)
            _print_answer(answer)


if __name__ == "__main__":
    main()
