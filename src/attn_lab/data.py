"""Character vocabulary and next-token windows.

This is deliberately the same code path as Day 16, with ``block`` defaulting to
64 instead of 32.  If the Transformer and the GRU were fed differently aligned
windows, the bits-per-character comparison would be meaningless before any
model quality entered the picture.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PAD = "<pad>"
UNK = "<unk>"
PAD_ID = 0
UNK_ID = 1
IGNORE = -100
SPECIALS = (PAD, UNK)


@dataclass
class Vocab:
    itos: list[str]
    stoi: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.stoi:
            self.stoi = {s: i for i, s in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str, min_count: int = 1) -> "Vocab":
        counts = Counter(text)
        chars = sorted(c for c, n in counts.items() if n >= min_count)
        return cls(itos=list(SPECIALS) + chars)

    @property
    def size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> np.ndarray:
        return np.array([self.stoi.get(c, UNK_ID) for c in text], dtype=np.int32)

    def decode(self, ids, skip_special: bool = True) -> str:
        out = []
        for i in np.asarray(ids).ravel():
            ch = self.itos[int(i)]
            if skip_special and ch in SPECIALS:
                continue
            out.append(ch)
        return "".join(out)

    def to_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_dict(cls, payload: dict) -> "Vocab":
        return cls(itos=list(payload["itos"]))


def split_ids(ids: np.ndarray, fractions=(0.8, 0.1, 0.1)) -> dict[str, np.ndarray]:
    """Contiguous train/val/test blocks. Fractions must sum to 1."""
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    n = len(ids)
    n_train = int(n * fractions[0])
    n_val = int(n * fractions[1])
    return {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }


@dataclass
class Windows:
    x: np.ndarray  # (N, T) int32
    y: np.ndarray  # (N, T) int32, IGNORE where no target
    mask: np.ndarray  # (N, T) float32, 1.0 where the target is real

    def __len__(self) -> int:
        return int(self.x.shape[0])

    @property
    def block(self) -> int:
        return int(self.x.shape[1])


def build_windows(
    ids: np.ndarray,
    block: int = 64,
    stride: int | None = None,
    pad_id: int = PAD_ID,
) -> Windows:
    """Cut ``ids`` into fixed-length next-token windows.

    ``y[t] = ids[start + t + 1]``.  The last position of a split has no target
    and is masked; a ragged final window is right-padded with ``<pad>`` and the
    padded positions are fully masked, so padding never reaches the loss.
    """
    if block < 2:
        raise ValueError("block must be at least 2 so there is a next token")
    stride = stride or block
    n = len(ids)
    xs, ys, ms = [], [], []
    for start in range(0, max(n - 1, 1), stride):
        chunk = ids[start : start + block]
        if len(chunk) < 2:
            break
        x = np.full(block, pad_id, dtype=np.int32)
        y = np.full(block, IGNORE, dtype=np.int32)
        m = np.zeros(block, dtype=np.float32)
        x[: len(chunk)] = chunk
        for t in range(len(chunk)):
            nxt = start + t + 1
            if nxt >= n:
                break
            y[t] = ids[nxt]
            m[t] = 1.0
        xs.append(x)
        ys.append(y)
        ms.append(m)
        if start + block >= n:
            break
    return Windows(x=np.stack(xs), y=np.stack(ys), mask=np.stack(ms))


def iter_batches(w: Windows, batch_size: int, rng: np.random.Generator, shuffle: bool = True):
    order = rng.permutation(len(w)) if shuffle else np.arange(len(w))
    for i in range(0, len(w), batch_size):
        idx = order[i : i + batch_size]
        yield w.x[idx], w.y[idx], w.mask[idx]


def load_vocab(path: str | Path) -> Vocab:
    return Vocab.from_dict(json.loads(Path(path).read_text()))


def save_vocab(vocab: Vocab, path: str | Path) -> None:
    Path(path).write_text(json.dumps(vocab.to_dict(), ensure_ascii=False, indent=1) + "\n")


__all__ = [
    "PAD",
    "UNK",
    "PAD_ID",
    "UNK_ID",
    "IGNORE",
    "Vocab",
    "Windows",
    "split_ids",
    "build_windows",
    "iter_batches",
    "save_vocab",
    "load_vocab",
]
