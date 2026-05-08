"""公共工具函数，供多个 Skill 复用。"""

from __future__ import annotations

from typing import List


def split_into_batches(paragraphs: List[str], num_batches: int) -> List[List[str]]:
    """将段落列表均匀分成 num_batches 批。

    例：10 段分 3 批 -> [4段, 3段, 3段]
    """
    n = len(paragraphs)
    if num_batches <= 0 or n == 0:
        return [paragraphs] if paragraphs else []
    num_batches = min(num_batches, n)
    batch_size = n // num_batches
    remainder = n % num_batches
    batches: List[List[str]] = []
    idx = 0
    for i in range(num_batches):
        size = batch_size + (1 if i < remainder else 0)
        batches.append(paragraphs[idx:idx + size])
        idx += size
    return batches
