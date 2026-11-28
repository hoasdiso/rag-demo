"""文档切片：优先按段落/句子切，超长文本再按字符窗口滑动。"""

from __future__ import annotations

import re

_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;])|\n+")


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


def _window(text: str, size: int, overlap: int) -> list[str]:
    if size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    step = max(1, size - max(0, overlap))
    return [text[i : i + size] for i in range(0, len(text), step)]


def split_text(text: str, chunk_size: int = 320, chunk_overlap: int = 60) -> list[str]:
    """返回带少量重叠的文本片段列表。"""

    text = text.strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []

    for paragraph in paragraphs:
        for sentence in _sentences(paragraph):
            if len(sentence) <= chunk_size:
                pieces.append(sentence)
            else:
                pieces.extend(_window(sentence, chunk_size, chunk_overlap))

    # 合并小片段，减少碎片化
    chunks: list[str] = []
    buffer = ""
    for piece in pieces:
        if not buffer:
            buffer = piece
        elif len(buffer) + len(piece) + 1 <= chunk_size:
            buffer = f"{buffer}\n{piece}"
        else:
            chunks.append(buffer)
            buffer = piece
    if buffer:
        chunks.append(buffer)

    # 为相邻片段补充上一片段的尾部，模拟递归切分器的 overlap
    if chunk_overlap > 0:
        overlapped: list[str] = []
        for i, chunk in enumerate(chunks):
            if i > 0:
                tail = chunks[i - 1][-chunk_overlap:]
                if len(tail) + len(chunk) + 1 <= chunk_size + chunk_overlap:
                    chunk = f"{tail}\n{chunk}"
            overlapped.append(chunk)
        chunks = overlapped

    return chunks
