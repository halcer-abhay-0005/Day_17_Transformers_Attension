"""N-gram baselines. Same code as Day 16 so the floor is the same floor.

An interpolated add-alpha n-gram, orders 1-4. No Kneser-Ney: the point is a
sanity floor for a 118k-parameter Transformer, not a leaderboard entry.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass
class NGramLM:
    order: int
    vocab: int
    alpha: float = 0.1

    def __post_init__(self) -> None:
        self.counts: dict[int, Counter] = {k: Counter() for k in range(1, self.order + 1)}
        self.contexts: dict[int, Counter] = {k: Counter() for k in range(1, self.order + 1)}
        if self.order == 1:
            base = np.ones(1)
        elif self.order == 2:
            base = np.array([0.7, 0.3])
        else:
            base = np.array([0.45, 0.25, 0.18, 0.12])[: self.order]
        self.weights = base / base.sum()

    def fit(self, ids: np.ndarray) -> "NGramLM":
        ids = np.asarray(ids)
        for k in range(1, self.order + 1):
            for i in range(k - 1, len(ids)):
                ctx = tuple(ids[i - k + 1 : i]) if k > 1 else ()
                self.counts[k][ctx + (int(ids[i]),)] += 1
                self.contexts[k][ctx] += 1
        return self

    def prob(self, history: np.ndarray, token: int) -> float:
        total = 0.0
        used = 0.0
        for k in range(min(self.order, len(history) + 1), 0, -1):
            ctx = tuple(int(v) for v in history[-(k - 1) :]) if k > 1 else ()
            num = self.counts[k].get(ctx + (token,), 0)
            den = self.contexts[k].get(ctx, 0)
            if den == 0:
                continue
            w = self.weights[k - 1]
            p = (num + self.alpha) / (den + self.alpha * self.vocab)
            total += w * p
            used += w
        if used == 0:
            return 1.0 / self.vocab
        return float(total / used)

    def evaluate(self, ids: np.ndarray) -> dict:
        ids = np.asarray(ids)
        nll = 0.0
        for i in range(1, len(ids)):
            nll -= np.log(self.prob(ids[:i], int(ids[i])))
        mean = nll / max(len(ids) - 1, 1)
        return {
            "loss": float(mean),
            "ppl": float(np.exp(mean)),
            "bpc": float(mean / np.log(2)),
            "tokens": int(len(ids) - 1),
        }


def all_baselines(train_ids: np.ndarray, test_ids: np.ndarray, vocab: int, orders=(1, 2, 3, 4)) -> list[dict]:
    rows = []
    for order in orders:
        out = NGramLM(order, vocab).fit(train_ids).evaluate(test_ids)
        out["model"] = f"{order}-gram"
        out["order"] = order
        rows.append(out)
    return rows
