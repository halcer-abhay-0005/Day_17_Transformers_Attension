"""Two small models, both trained with hand-written gradients.

* :class:`CharTransformer` — decoder-only character language model: token
  embedding + learned position embedding, N pre-LN blocks under a causal mask,
  final layer norm, linear readout.  This is the model the report compares with
  Day 16's GRU.
* :class:`AttentionTagger` — one block, no causal mask (or with one, as an
  ablation), per-position classification head.  This is the port of Day 16's
  last-occurrence task that the Day 16 report listed as tomorrow's plan.

The backward pass is written out rather than derived by an autodiff library.
Every gradient has a finite-difference test in ``tests/test_model.py``; the
point of the exercise is that the equations are checkable.
"""

from __future__ import annotations

import numpy as np

from .attention import causal_mask
from .block import TransformerBlock, TransformerEncoder
from .nn import (
    count_params,
    dropout_backward,
    dropout_forward,
    layer_norm_backward,
    layer_norm_forward,
    masked_cross_entropy,
)


class CharTransformer:
    """Decoder-only Transformer language model over characters."""

    def __init__(
        self,
        vocab: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        block: int = 64,
        d_ff: int | None = None,
        seed: int = 0,
        use_positional: bool = True,
        dropout: float = 0.0,
    ) -> None:
        self.vocab = int(vocab)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.block = int(block)
        self.d_ff = int(d_ff or 4 * d_model)
        self.use_positional = bool(use_positional)
        self.dropout = float(dropout)
        rng = np.random.default_rng(seed)
        self.E = rng.normal(0.0, 0.02, size=(self.vocab, self.d_model))
        self.P = rng.normal(0.0, 0.02, size=(self.block, self.d_model))
        self.encoder = TransformerEncoder(
            self.d_model,
            self.n_heads,
            self.n_layers,
            self.d_ff,
            seed=seed + 101,
            prefix="enc",
        )
        self.Wout = rng.normal(0.0, 1.0 / np.sqrt(self.d_model), size=(self.d_model, self.vocab))
        self.bout = np.zeros(self.vocab)

    # -- plumbing -----------------------------------------------------------
    def params(self) -> dict[str, np.ndarray]:
        out = {"E": self.E, "P": self.P, "Wout": self.Wout, "bout": self.bout}
        out.update(self.encoder.params())
        return out

    def config(self) -> dict:
        return {
            "arch": "transformer",
            "vocab": self.vocab,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "block": self.block,
            "d_ff": self.d_ff,
            "use_positional": self.use_positional,
            "dropout": self.dropout,
        }

    def state_dict(self) -> dict[str, np.ndarray]:
        return self.params()

    def load_state_dict(self, arrays: dict[str, np.ndarray]) -> None:
        for k, p in self.params().items():
            p[...] = arrays[k]

    # -- forward / backward -------------------------------------------------
    def forward(
        self,
        ids: np.ndarray,
        causal: bool = True,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Logits (B, T, V) and a cache. ``causal=False`` is the leakage demo."""
        b, t = ids.shape
        if t > self.block:
            raise ValueError(f"sequence length {t} exceeds block {self.block}")
        x = self.E[ids]
        if self.use_positional:
            x = x + self.P[:t]
        x, emb_mask = dropout_forward(x, self.dropout, rng, training)
        mask = causal_mask(t) if causal else None
        h, enc_cache = self.encoder.forward(x, mask, None, self.dropout, rng, training)
        logits = h @ self.Wout + self.bout
        return logits, {"ids": ids, "x0": x, "h": h, "enc": enc_cache, "t": t, "emb_mask": emb_mask}

    def loss_and_grad(
        self,
        ids: np.ndarray,
        targets: np.ndarray,
        mask: np.ndarray,
        causal: bool = True,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, dict[str, np.ndarray], dict]:
        logits, cache = self.forward(ids, causal=causal, training=training, rng=rng)
        loss, dlogits, probs = masked_cross_entropy(logits, targets, mask)
        d, v = self.d_model, self.vocab
        flat = dlogits.reshape(-1, v)
        dWout = cache["h"].reshape(-1, d).T @ flat
        dbout = flat.sum(axis=0)
        dh = dlogits @ self.Wout.T
        dx0, grads = self.encoder.backward(dh, cache["enc"])
        dx0 = dropout_backward(dx0, cache["emb_mask"])

        dP = np.zeros_like(self.P)
        if self.use_positional:
            dP[: cache["t"]] = dx0.sum(axis=0)
        dE = np.zeros_like(self.E)
        np.add.at(dE, cache["ids"].reshape(-1), dx0.reshape(-1, d))

        grads["E"] = dE
        grads["P"] = dP
        grads["Wout"] = dWout
        grads["bout"] = dbout

        pred = probs.argmax(axis=-1)
        valid = (mask > 0) & (targets >= 0)
        acc = float((pred[valid] == targets[valid]).mean()) if valid.any() else float("nan")
        return loss, grads, {"probs": probs, "acc": acc}

    def hidden(self, ids: np.ndarray, causal: bool = True) -> np.ndarray:
        """Final layer-norm output, shape (B, T, D)."""
        return self.forward(ids, causal=causal)[1]["h"]

    def attention_weights(self, ids: np.ndarray, layer: int = 0, causal: bool = True) -> np.ndarray:
        """(B, H, T, T) attention probabilities for one layer."""
        _, cache = self.forward(ids, causal=causal)
        return cache["enc"]["blocks"][layer]["c_attn"]["weights"]


class AttentionTagger:
    """One pre-LN block plus a per-position linear head."""

    def __init__(
        self,
        vocab: int,
        d_model: int = 32,
        n_heads: int = 2,
        block: int = 24,
        n_classes: int = 2,
        causal: bool = False,
        seed: int = 0,
        use_positional: bool = True,
        dropout: float = 0.0,
    ) -> None:
        self.vocab = int(vocab)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.block = int(block)
        self.n_classes = int(n_classes)
        self.causal = bool(causal)
        self.use_positional = bool(use_positional)
        self.dropout = float(dropout)
        rng = np.random.default_rng(seed)
        self.E = rng.normal(0.0, 0.02, size=(self.vocab, self.d_model))
        self.P = rng.normal(0.0, 0.02, size=(self.block, self.d_model))
        self.block0 = TransformerBlock(
            self.d_model, self.n_heads, seed=seed + 31, prefix="blk"
        )
        self.lnf_g = np.ones(self.d_model)
        self.lnf_b = np.zeros(self.d_model)
        self.Wy = rng.normal(0.0, 1.0 / np.sqrt(self.d_model), size=(self.d_model, self.n_classes))
        self.by = np.zeros(self.n_classes)

    def params(self) -> dict[str, np.ndarray]:
        out = {
            "E": self.E,
            "P": self.P,
            "lnf.g": self.lnf_g,
            "lnf.b": self.lnf_b,
            "Wy": self.Wy,
            "by": self.by,
        }
        out.update(self.block0.params())
        return out

    def config(self) -> dict:
        return {
            "arch": "attention-tagger",
            "vocab": self.vocab,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "block": self.block,
            "n_classes": self.n_classes,
            "causal": self.causal,
            "use_positional": self.use_positional,
            "dropout": self.dropout,
        }

    def state_dict(self) -> dict[str, np.ndarray]:
        return self.params()

    def load_state_dict(self, arrays: dict[str, np.ndarray]) -> None:
        for k, p in self.params().items():
            p[...] = arrays[k]

    def forward(
        self,
        ids: np.ndarray,
        mask: np.ndarray | None = None,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, dict]:
        b, t = ids.shape
        if t > self.block:
            raise ValueError(f"sequence length {t} exceeds block {self.block}")
        if mask is None and self.causal:
            mask = causal_mask(t)
        x = self.E[ids]
        if self.use_positional:
            x = x + self.P[:t]
        x, emb_mask = dropout_forward(x, self.dropout, rng, training)
        h, block_cache = self.block0.forward(x, mask, None, self.dropout, rng, training)
        z, ln_cache = layer_norm_forward(h, self.lnf_g, self.lnf_b)
        logits = z @ self.Wy + self.by
        return logits, {
            "ids": ids,
            "x0": x,
            "h": h,
            "z": z,
            "block": block_cache,
            "ln": ln_cache,
            "t": t,
            "emb_mask": emb_mask,
        }

    def loss_and_grad(
        self,
        ids: np.ndarray,
        targets: np.ndarray,
        mask: np.ndarray,
        attn_mask: np.ndarray | None = None,
        training: bool = False,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, dict[str, np.ndarray], dict]:
        logits, cache = self.forward(ids, attn_mask, training=training, rng=rng)
        loss, dlogits, probs = masked_cross_entropy(logits, targets, mask)
        d = self.d_model
        flat = dlogits.reshape(-1, self.n_classes)
        dWy = cache["z"].reshape(-1, d).T @ flat
        dby = flat.sum(axis=0)
        dz = dlogits @ self.Wy.T
        dh, dg, db = layer_norm_backward(dz, cache["ln"])
        dx0, _, grads = self.block0.backward(dh, cache["block"])
        dx0 = dropout_backward(dx0, cache["emb_mask"])

        dP = np.zeros_like(self.P)
        if self.use_positional:
            dP[: cache["t"]] = dx0.sum(axis=0)
        dE = np.zeros_like(self.E)
        np.add.at(dE, cache["ids"].reshape(-1), dx0.reshape(-1, d))

        grads.update(
            {
                "E": dE,
                "P": dP,
                "lnf.g": dg,
                "lnf.b": db,
                "Wy": dWy,
                "by": dby,
            }
        )
        pred = probs.argmax(axis=-1)
        valid = mask > 0
        acc = float((pred[valid] == targets[valid]).mean()) if valid.any() else float("nan")
        return loss, grads, {"probs": probs, "acc": acc}

    def hidden(self, ids: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        return self.forward(ids, mask)[1]["z"]


def build_model(arch: str, **kwargs):
    if arch == "transformer":
        return CharTransformer(**kwargs)
    if arch == "attention-tagger":
        return AttentionTagger(**kwargs)
    raise ValueError(f"unknown arch {arch!r}")


__all__ = ["CharTransformer", "AttentionTagger", "build_model", "count_params"]
