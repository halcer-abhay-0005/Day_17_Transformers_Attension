"""The last-occurrence tagging task, now with attention.

Same synthetic task as Day 16: label a position 1 when its symbol never appears
again later in the window.  The label is defined by the future, which is what
makes the task a clean probe of masking:

* **bidirectional** attention (no mask) sees the whole window and should be
  close to ceiling;
* **causal** attention can only see the prefix, so it has to infer "this is the
  last occurrence" without knowing what comes next;
* the bidirectional model run with a **prefix mask** is the streaming case: same
  weights, future hidden.  Because the model is one block deep, a prefix mask
  gives exactly the per-position streaming computation, with no approximation.

The gap between the last two rows is the price of training on information that
will not be there at serving time.  Day 16 measured it for a BiLSTM; this file
measures it for attention.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import data
from .attention import prefix_mask
from .model import AttentionTagger
from .nn import Adam, clip_grads


def make_last_occurrence(n_seq: int, length: int, n_symbols: int, seed: int = 0) -> data.Windows:
    """Windows where label 1 means "this symbol never appears again later"."""
    if length < 2:
        raise ValueError("length must be at least 2")
    rng = np.random.default_rng(seed)
    x = rng.integers(0, n_symbols, size=(n_seq, length), dtype=np.int32)
    y = np.zeros_like(x)
    for i in range(length):
        later = x[:, i + 1 :] == x[:, i : i + 1]
        y[:, i] = (~later.any(axis=1)).astype(np.int32)
    mask = np.ones_like(x, dtype=np.float32)
    return data.Windows(x=x, y=y, mask=mask)


@dataclass
class TaggerConfig:
    epochs: int = 10
    batch_size: int = 64
    lr: float = 3e-3
    clip_norm: float = 1.0
    seed: int = 0
    dropout: float = 0.0
    weight_decay: float = 0.0


def train_tagger(model: AttentionTagger, train_w, val_w, cfg: TaggerConfig, verbose: bool = True) -> dict:
    rng = np.random.default_rng(cfg.seed)
    drop_rng = np.random.default_rng(cfg.seed + 12345)
    adam = Adam(model.params(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "clip": []}
    for epoch in range(1, cfg.epochs + 1):
        losses, accs, clips = [], [], 0
        for x, y, mask in data.iter_batches(train_w, cfg.batch_size, rng, shuffle=True):
            loss, grads, info = model.loss_and_grad(x, y, mask, training=True, rng=drop_rng)
            _, clipped = clip_grads(grads, cfg.clip_norm)
            clips += int(clipped)
            adam.step(model.params(), grads)
            losses.append(loss)
            accs.append(info["acc"])
        val = evaluate_tagger(model, val_w)
        history["epoch"].append(epoch)
        history["train_loss"].append(float(np.mean(losses)))
        history["train_acc"].append(float(np.mean(accs)))
        history["val_loss"].append(val["loss"])
        history["val_acc"].append(val["acc"])
        history["clip"].append(clips)
        if verbose:
            print(
                f"  epoch {epoch:02d} | train loss {np.mean(losses):.4f} acc {np.mean(accs):.3f} "
                f"| val acc {val['acc']:.3f} recall {val['pos_recall']:.3f} | clipped {clips}",
                flush=True,
            )
    return history


def evaluate_tagger(
    model: AttentionTagger,
    windows: data.Windows,
    streaming: bool = False,
    batch_size: int = 256,
) -> dict:
    """Accuracy, loss, per-position accuracy and positive-class recall.

    ``streaming=True`` replaces the model's own mask with a prefix mask.  For a
    bidirectional model that is the deployed-causally case; for a causal model
    it changes nothing, which is the control.
    """
    preds = []
    total_nll, total = 0.0, 0.0
    t = windows.x.shape[1]
    mask_override = prefix_mask(t) if streaming else None
    for i in range(0, len(windows), batch_size):
        x = windows.x[i : i + batch_size]
        y = windows.y[i : i + batch_size]
        mask = windows.mask[i : i + batch_size]
        logits, _ = model.forward(x, mask_override)
        logp = logits - logits.max(axis=-1, keepdims=True)
        logp = logp - np.log(np.exp(logp).sum(axis=-1, keepdims=True))
        valid = mask > 0
        safe_y = np.where(valid, y, 0)
        picked = np.take_along_axis(logp, safe_y[..., None], axis=-1)[..., 0]
        total_nll += float(-picked[valid].sum())
        total += float(valid.sum())
        preds.append(logits.argmax(axis=-1))
    pred = np.concatenate(preds)
    y = windows.y
    mask = windows.mask > 0
    acc = float((pred[mask] == y[mask]).mean())
    per_pos = [
        float((pred[:, j][mask[:, j]] == y[:, j][mask[:, j]]).mean())
        for j in range(y.shape[1])
    ]
    tp = float(((pred == 1) & (y == 1) & mask).sum())
    fp = float(((pred == 1) & (y == 0) & mask).sum())
    fn = float(((pred == 0) & (y == 1) & mask).sum())
    return {
        "acc": acc,
        "loss": total_nll / max(total, 1.0),
        "per_position": per_pos,
        "pos_recall": tp / max(tp + fn, 1.0),
        "pos_precision": tp / max(tp + fp, 1.0),
    }


def accuracy_by_bucket(per_position: list[float], n_buckets: int = 3) -> list[float]:
    t = len(per_position)
    edges = np.linspace(0, t, n_buckets + 1).astype(int)
    return [float(np.mean(per_position[edges[i] : edges[i + 1]])) for i in range(n_buckets)]


def save_tagger(model: AttentionTagger, path_stem: str | Path, extra: dict | None = None) -> dict:
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(stem.with_suffix(".npz"), **model.state_dict())
    meta = {"config": model.config(), "params": int(sum(p.size for p in model.params().values())), **(extra or {})}
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_tagger(stem: str | Path) -> tuple[AttentionTagger, dict]:
    stem = Path(stem)
    meta = json.loads(stem.with_suffix(".json").read_text())
    config = dict(meta["config"])
    config.pop("arch")
    model = AttentionTagger(**config)
    with np.load(stem.with_suffix(".npz")) as arrays:
        model.load_state_dict({k: arrays[k] for k in arrays.files})
    return model, meta
