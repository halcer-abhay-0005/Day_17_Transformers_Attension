"""Feed-forward layer, pre-LN Transformer blocks, and a stack.

Pre-LN, not post-LN: the residual stream is never normalised between blocks, so
the gradient path from the loss to the first embedding is a sum of identity
terms plus the block branches.  That is the version that trains without a long
warmup, and it is what GPT-2 and most modern decoders use.  The original
"Attention Is All You Need" block is post-LN; the difference is drawn in
``docs/architecture.md`` and is one line of code here (where the norm sits).
"""

from __future__ import annotations

import numpy as np

from .attention import MultiHeadAttention
from .nn import (
    dropout_backward,
    dropout_forward,
    gelu_backward,
    gelu_forward,
    layer_norm_backward,
    layer_norm_forward,
)


class FeedForward:
    """Position-wise MLP: D -> 4D -> D with a GELU in between.

    "Position-wise" means the same weights are applied to every position
    independently.  It is where most of a Transformer block's parameters live
    (2/3 of them at the usual 4x ratio).
    """

    def __init__(self, d_model: int, d_ff: int | None = None, seed: int = 0, prefix: str = "ff") -> None:
        self.d_model = int(d_model)
        self.d_ff = int(d_ff or 4 * d_model)
        self.prefix = prefix
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(d_model), size=(d_model, self.d_ff))
        self.b1 = np.zeros(self.d_ff)
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(self.d_ff), size=(self.d_ff, d_model))
        self.b2 = np.zeros(d_model)

    def params(self) -> dict[str, np.ndarray]:
        return {
            f"{self.prefix}.W1": self.W1,
            f"{self.prefix}.b1": self.b1,
            f"{self.prefix}.W2": self.W2,
            f"{self.prefix}.b2": self.b2,
        }

    def forward(
        self,
        x: np.ndarray,
        dropout_p: float = 0.0,
        rng: np.random.Generator | None = None,
        training: bool = False,
    ) -> tuple[np.ndarray, dict]:
        z = x @ self.W1 + self.b1
        a, _ = gelu_forward(z)
        a_used, drop_mask = dropout_forward(a, dropout_p, rng, training)
        y = a_used @ self.W2 + self.b2
        return y, {"x": x, "z": z, "a": a, "a_used": a_used, "drop_mask": drop_mask}

    def backward(self, dy: np.ndarray, cache: dict) -> tuple[np.ndarray, dict]:
        x, z, a_used = cache["x"], cache["z"], cache["a_used"]
        d, f = self.d_model, self.d_ff
        dW2 = a_used.reshape(-1, f).T @ dy.reshape(-1, d)
        db2 = dy.sum(axis=(0, 1))
        da_used = dy @ self.W2.T
        da = dropout_backward(da_used, cache["drop_mask"])
        dz = gelu_backward(da, z)
        dW1 = x.reshape(-1, d).T @ dz.reshape(-1, f)
        db1 = dz.sum(axis=(0, 1))
        dx = dz @ self.W1.T
        grads = {
            f"{self.prefix}.W1": dW1,
            f"{self.prefix}.b1": db1,
            f"{self.prefix}.W2": dW2,
            f"{self.prefix}.b2": db2,
        }
        return dx, grads


class _LayerNorm:
    """Small parameter holder so the naming stays consistent."""

    def __init__(self, d_model: int, prefix: str) -> None:
        self.g = np.ones(d_model)
        self.b = np.zeros(d_model)
        self.prefix = prefix

    def params(self) -> dict[str, np.ndarray]:
        return {f"{self.prefix}.g": self.g, f"{self.prefix}.b": self.b}


class TransformerBlock:
    """Pre-LN self-attention block (encoder or decoder, decided by the mask)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int | None = None,
        seed: int = 0,
        prefix: str = "b0",
    ) -> None:
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.prefix = prefix
        self.ln1 = _LayerNorm(d_model, f"{prefix}.ln1")
        self.ln2 = _LayerNorm(d_model, f"{prefix}.ln2")
        self.attn = MultiHeadAttention(d_model, n_heads, seed=seed, prefix=f"{prefix}.attn")
        self.ff = FeedForward(d_model, d_ff, seed=seed + 1, prefix=f"{prefix}.ff")

    def params(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        out.update(self.ln1.params())
        out.update(self.attn.params())
        out.update(self.ln2.params())
        out.update(self.ff.params())
        return out

    def forward(
        self,
        x: np.ndarray,
        mask: np.ndarray | None = None,
        memory: np.ndarray | None = None,
        dropout_p: float = 0.0,
        rng: np.random.Generator | None = None,
        training: bool = False,
    ) -> tuple[np.ndarray, dict]:
        a, c_ln1 = layer_norm_forward(x, self.ln1.g, self.ln1.b)
        h, c_attn = self.attn.forward(a, mask, memory, dropout_p, rng, training)
        h_used, h_mask = dropout_forward(h, dropout_p, rng, training)
        x1 = x + h_used
        b, c_ln2 = layer_norm_forward(x1, self.ln2.g, self.ln2.b)
        f, c_ff = self.ff.forward(b, dropout_p, rng, training)
        f_used, f_mask = dropout_forward(f, dropout_p, rng, training)
        y = x1 + f_used
        return y, {
            "c_ln1": c_ln1,
            "c_attn": c_attn,
            "h_mask": h_mask,
            "c_ln2": c_ln2,
            "c_ff": c_ff,
            "f_mask": f_mask,
        }

    def backward(self, dy: np.ndarray, cache: dict) -> tuple[np.ndarray, np.ndarray | None, dict]:
        dx1 = dy.copy()
        dff, grads_ff = self.ff.backward(dropout_backward(dy, cache["f_mask"]), cache["c_ff"])
        dln2, dg2, db2 = layer_norm_backward(dff, cache["c_ln2"])
        dx1 += dln2

        da, dmemory, grads_attn = self.attn.backward(
            dropout_backward(dx1, cache["h_mask"]), cache["c_attn"]
        )
        dln1, dg1, db1 = layer_norm_backward(da, cache["c_ln1"])
        dx = dx1 + dln1

        grads: dict[str, np.ndarray] = {
            f"{self.prefix}.ln1.g": dg1,
            f"{self.prefix}.ln1.b": db1,
            f"{self.prefix}.ln2.g": dg2,
            f"{self.prefix}.ln2.b": db2,
        }
        grads.update(grads_attn)
        grads.update(grads_ff)
        return dx, dmemory, grads


class TransformerDecoderBlock:
    """Pre-LN decoder block: masked self-attention, cross-attention, MLP.

    Included so the encoder-decoder pattern is something the repository can
    actually run (shape walkthrough, gradient check) rather than a diagram with
    no code behind it.  The trained language model does not use it.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int | None = None,
        seed: int = 0,
        prefix: str = "d0",
    ) -> None:
        self.prefix = prefix
        self.ln1 = _LayerNorm(d_model, f"{prefix}.ln1")
        self.self_attn = MultiHeadAttention(d_model, n_heads, seed=seed, prefix=f"{prefix}.self")
        self.ln2 = _LayerNorm(d_model, f"{prefix}.ln2")
        self.cross_attn = MultiHeadAttention(d_model, n_heads, seed=seed + 3, prefix=f"{prefix}.cross")
        self.ln3 = _LayerNorm(d_model, f"{prefix}.ln3")
        self.ff = FeedForward(d_model, d_ff, seed=seed + 1, prefix=f"{prefix}.ff")

    def params(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for ln in (self.ln1, self.ln2, self.ln3):
            out.update(ln.params())
        out.update(self.self_attn.params())
        out.update(self.cross_attn.params())
        out.update(self.ff.params())
        return out

    def forward(
        self,
        x: np.ndarray,
        memory: np.ndarray,
        self_mask: np.ndarray | None = None,
        cross_mask: np.ndarray | None = None,
        dropout_p: float = 0.0,
        rng: np.random.Generator | None = None,
        training: bool = False,
    ) -> tuple[np.ndarray, dict]:
        a, c1 = layer_norm_forward(x, self.ln1.g, self.ln1.b)
        h, c_self = self.self_attn.forward(a, self_mask, None, dropout_p, rng, training)
        h_used, h_mask = dropout_forward(h, dropout_p, rng, training)
        x1 = x + h_used
        b, c2 = layer_norm_forward(x1, self.ln2.g, self.ln2.b)
        c, c_cross = self.cross_attn.forward(b, cross_mask, memory, dropout_p, rng, training)
        c_used, c_mask = dropout_forward(c, dropout_p, rng, training)
        x2 = x1 + c_used
        d, c3 = layer_norm_forward(x2, self.ln3.g, self.ln3.b)
        f, c_ff = self.ff.forward(d, dropout_p, rng, training)
        f_used, f_mask = dropout_forward(f, dropout_p, rng, training)
        y = x2 + f_used
        return y, {
            "c1": c1,
            "c_self": c_self,
            "h_mask": h_mask,
            "c2": c2,
            "c_cross": c_cross,
            "c_mask": c_mask,
            "c3": c3,
            "c_ff": c_ff,
            "f_mask": f_mask,
        }

    def backward(self, dy: np.ndarray, cache: dict) -> tuple[np.ndarray, np.ndarray, dict]:
        dx2 = dy.copy()
        dff, g_ff = self.ff.backward(dropout_backward(dy, cache["f_mask"]), cache["c_ff"])
        dln3, dg3, db3 = layer_norm_backward(dff, cache["c3"])
        dx2 += dln3

        db, dmemory, g_cross = self.cross_attn.backward(
            dropout_backward(dx2, cache["c_mask"]), cache["c_cross"]
        )
        dln2, dg2, db2 = layer_norm_backward(db, cache["c2"])
        dx2 += dln2

        da, _, g_self = self.self_attn.backward(
            dropout_backward(dx2, cache["h_mask"]), cache["c_self"]
        )
        dln1, dg1, db1 = layer_norm_backward(da, cache["c1"])
        dx = dx2 + dln1

        grads: dict[str, np.ndarray] = {
            f"{self.prefix}.ln1.g": dg1,
            f"{self.prefix}.ln1.b": db1,
            f"{self.prefix}.ln2.g": dg2,
            f"{self.prefix}.ln2.b": db2,
            f"{self.prefix}.ln3.g": dg3,
            f"{self.prefix}.ln3.b": db3,
        }
        grads.update(g_self)
        grads.update(g_cross)
        grads.update(g_ff)
        return dx, dmemory, grads


class TransformerEncoder:
    """Embedding-free stack of blocks plus a final layer norm.

    The model classes own the embeddings; this owns the depth.  Keeping the
    split here makes the parameter count in ``docs/shapes.md`` add up.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int | None = None,
        seed: int = 0,
        prefix: str = "enc",
    ) -> None:
        self.d_model = int(d_model)
        self.blocks = [
            TransformerBlock(d_model, n_heads, d_ff, seed=seed + 17 * i, prefix=f"{prefix}.b{i}")
            for i in range(n_layers)
        ]
        self.lnf = _LayerNorm(d_model, f"{prefix}.lnf")

    def params(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for block in self.blocks:
            out.update(block.params())
        out.update(self.lnf.params())
        return out

    def forward(
        self,
        x: np.ndarray,
        mask: np.ndarray | None = None,
        memory: np.ndarray | None = None,
        dropout_p: float = 0.0,
        rng: np.random.Generator | None = None,
        training: bool = False,
    ) -> tuple[np.ndarray, dict]:
        caches = []
        for block in self.blocks:
            x, cache = block.forward(x, mask, memory, dropout_p, rng, training)
            caches.append(cache)
        y, c_lnf = layer_norm_forward(x, self.lnf.g, self.lnf.b)
        return y, {"blocks": caches, "c_lnf": c_lnf}

    def backward(self, dy: np.ndarray, cache: dict) -> tuple[np.ndarray, dict]:
        dx, dg, db = layer_norm_backward(dy, cache["c_lnf"])
        grads: dict[str, np.ndarray] = {f"{self.lnf.prefix}.g": dg, f"{self.lnf.prefix}.b": db}
        for block, bcache in zip(reversed(self.blocks), reversed(cache["blocks"])):
            dx, _, bg = block.backward(dx, bcache)
            grads.update(bg)
        return dx, grads
