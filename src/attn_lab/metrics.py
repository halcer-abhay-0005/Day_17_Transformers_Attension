"""Metrics that are cheap to compute and hard to game.

Bits per character is comparable across vocabularies; perplexity is not, which
is why both are written down and only one is used for comparisons.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np


def bpc(loss_nats: float) -> float:
    return float(loss_nats / np.log(2))


def distinct_n(text: str, n: int) -> float:
    """Unique / total character n-grams. 1.0 is maximally varied."""
    text = re.sub(r"\s+", " ", text)
    if len(text) < n:
        return 0.0
    grams = [text[i : i + n] for i in range(len(text) - n + 1)]
    return float(len(set(grams)) / len(grams))


def longest_repeat(text: str) -> tuple[int, str]:
    """Longest substring occurring at least twice (small inputs only)."""
    n = len(text)
    if n < 2:
        return 0, ""
    best = 0
    best_end = 0
    prev = [0] * (n + 1)
    for i in range(1, n + 1):
        cur = [0] * (n + 1)
        for j in range(1, i):
            if text[i - 1] == text[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
                    best_end = i
        prev = cur
    return best, text[best_end - best : best_end]


def word_ngrams(text: str, n: int) -> Counter:
    words = re.findall(r"\S+", text.lower())
    return Counter(tuple(words[i : i + n]) for i in range(len(words) - n + 1))


def copy_rate(generated: str, train_text: str, n: int = 8) -> float:
    """Share of generated word n-grams that appear verbatim in the training text."""
    gen = word_ngrams(generated, n)
    if not gen:
        return float("nan")
    train = set(word_ngrams(train_text, n))
    hits = sum(c for gram, c in gen.items() if gram in train)
    return float(hits / sum(gen.values()))


def summarise_sample(text: str, train_text: str) -> dict:
    rep_len, rep = longest_repeat(text)
    return {
        "chars": len(text),
        "distinct_1": distinct_n(text, 1),
        "distinct_2": distinct_n(text, 2),
        "distinct_3": distinct_n(text, 3),
        "longest_repeat": rep_len,
        "longest_repeat_text": rep,
        "copy_rate_8word": copy_rate(text, train_text, 8),
    }


def majority_baseline(y: np.ndarray, mask: np.ndarray | None = None) -> float:
    vals = y.reshape(-1) if mask is None else y[mask > 0].reshape(-1)
    if vals.size == 0:
        return float("nan")
    counts = np.bincount(vals.astype(int))
    return float(counts.max() / vals.size)
