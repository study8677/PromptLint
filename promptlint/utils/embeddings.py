from __future__ import annotations

import math
from collections.abc import Iterable
from itertools import combinations

from promptlint.utils.data import finite


def valid_vector(value: object) -> bool:
    return isinstance(value, list) and bool(value) and all(finite(x) for x in value)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if not valid_vector(vec_a) or not valid_vector(vec_b) or len(vec_a) != len(vec_b):
        return 0.0
    scale_a, scale_b = max(map(abs, vec_a)), max(map(abs, vec_b))
    if not scale_a or not scale_b:
        return 0.0
    a = [x / scale_a for x in vec_a]
    b = [x / scale_b for x in vec_b]
    dot = sum(x * y for x, y in zip(a, b))
    return max(0.0, min(1.0, dot / (math.hypot(*a) * math.hypot(*b))))


def average_pairwise_cosine(vectors: Iterable[list[float]]) -> float:
    vecs = list(vectors)
    n = len(vecs)
    if n < 2:
        return 1.0
    return sum(cosine_similarity(a, b) for a, b in combinations(vecs, 2)) / (n * (n - 1) // 2)
