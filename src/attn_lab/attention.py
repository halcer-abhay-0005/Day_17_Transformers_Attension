"""Scaled dot-product attention and multi-head projections, with gradients.

The whole file is about one equation::

    Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + mask) V

Two shape conventions matter and are easy to mix up:

* ``(B, T, D)`` is the outside world: batch, sequence, model width.
* ``(B, H, T, d_head)`` is the inside of a head, with ``D = H * d_head``.

``split_heads`` and ``merge_heads`` are the only places that transpose between
them.  Every function states its shapes in the docstring because the first bug
in every attention implementation is a silent broadcast that still produces a
number.
"""

from __future__ import annotations

import numpy as np

from .nn import NEG_INF, dropout_backward, dropout_forward, softmax


def causal_mask(t: int) -> np.ndarray:
    """Additive mask of shape (T, T); position ``q`` may not see ``k > q``.

    ``-1e9`` rather than ``-inf``: ``-inf`` produces NaN when a whole row is
    masked, and NaN propagates through the residual stream without complaint.
    """
    return np.triu(np.full((t, t), NEG_INF, dtype=np.float64), k=1)


def prefix_mask(t: int) -> np.ndarray:
    """Alias used by the streaming experiment: same matrix, different story."""
    return causal_mask(t)


def padding_mask(lengths: np.ndarray, t: int) -> np.ndarray:
    """(B, 1, 1, T) additive mask for right-padded batches."""
    valid = np.arange(t)[None, :] < np.asarray(lengths)[:, None]
    return np.where(valid, 0.0, NEG_INF)[:, None, None, :]


def split_heads(x: np.ndarray, n_heads: int) -> np.ndarray:
    """(B, T, D) -> (B, H, T, D/H)."""
    b, t, d = x.shape
    if d % n_heads:
        raise ValueError(f"d_model={d} is not divisible by n_heads={n_heads}")
    return x.reshape(b, t, n_heads, d // n_heads).transpose(0, 2, 1, 3)


def merge_heads(x: np.ndarray) -> np.ndarray:
    """(B, H, T, D/H) -> (B, T, D)."""
    b, h, t, dh = x.shape
    return x.transpose(0, 2, 1, 3).reshape(b, t, h * dh)


def scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Attention over the last two axes.

    ``q`` is (..., Tq, d_k), ``k``/``v`` are (..., Tk, d_k)/(..., Tk, d_v).
    ``mask`` broadcasts to (..., Tq, Tk).  Returns ``(context, weights)``.
    """
    dk = q.shape[-1]
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(dk)
    if mask is not None:
        scores = scores + mask
    weights = softmax(scores, axis=-1)
    return weights @ v, weights


def attention_entropy(weights: np.ndarray) -> np.ndarray:
    """Shannon entropy (nats) of each attention row; 0 means a hard lookup.

    Computed over the last axis, so the result has the shape of the query axes.
    Zeros are excluded exactly rather than clipped: a one-hot row has entropy 0,
    not ``4 * 1e-12 * log(1e12)``, and a probe table should not need a tolerance
    to report that.
    """
    w = np.asarray(weights, dtype=np.float64)
    positive = w > 0.0
    safe = np.where(positive, w, 1.0)
    return -(np.where(positive, w * np.log(safe), 0.0)).sum(axis=-1)


class MultiHeadAttention:
    """Self-attention, or cross-attention when ``memory`` is supplied.

    Parameters are four ``(D, D)`` projections.  There is no bias on the output
    projection in GPT-2; here every projection has one, because removing it
    would be one more thing to explain and it costs ``D`` numbers.
    """

    def __init__(self, d_model: int, n_heads: int, seed: int = 0, prefix: str = "attn") -> None:
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = self.d_model // self.n_heads
        self.prefix = prefix
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(self.d_model)
        self.Wq = rng.normal(0.0, scale, size=(d_model, d_model))
        self.Wk = rng.normal(0.0, scale, size=(d_model, d_model))
        self.Wv = rng.normal(0.0, scale, size=(d_model, d_model))
        self.Wo = rng.normal(0.0, scale, size=(d_model, d_model))
        self.bq = np.zeros(d_model)
        self.bk = np.zeros(d_model)
        self.bv = np.zeros(d_model)
        self.bo = np.zeros(d_model)

    def params(self) -> dict[str, np.ndarray]:
        return {
            f"{self.prefix}.Wq": self.Wq,
            f"{self.prefix}.Wk": self.Wk,
            f"{self.prefix}.Wv": self.Wv,
            f"{self.prefix}.Wo": self.Wo,
            f"{self.prefix}.bq": self.bq,
            f"{self.prefix}.bk": self.bk,
            f"{self.prefix}.bv": self.bv,
            f"{self.prefix}.bo": self.bo,
        }

    def forward(
        self,
        x: np.ndarray,
        mask: np.ndarray | None = None,
        memory: np.ndarray | None = None,
        dropout_p: float = 0.0,
        rng: np.random.Generator | None = None,
        training: bool = False,
    ) -> tuple[np.ndarray, dict]:
        """``x`` is (B, Tq, D); ``memory`` is (B, Tk, D) for cross-attention.

        Attention dropout is applied to the softmax weights, not to the output.
        The undropped weights stay in the cache because the softmax backward
        needs the distribution that produced the scores, and the probes want to
        see it too.
        """
        source = x if memory is None else memory
        q = x @ self.Wq + self.bq
        k = source @ self.Wk + self.bk
        v = source @ self.Wv + self.bv
        qh = split_heads(q, self.n_heads)
        kh = split_heads(k, self.n_heads)
        vh = split_heads(v, self.n_heads)
        _, weights = scaled_dot_product_attention(qh, kh, vh, mask)
        weights_used, drop_mask = dropout_forward(weights, dropout_p, rng, training)
        ctx = weights_used @ vh
        ctx_merged = merge_heads(ctx)
        out = ctx_merged @ self.Wo + self.bo
        cache = {
            "x": x,
            "source": source,
            "qh": qh,
            "kh": kh,
            "vh": vh,
            "weights": weights,
            "weights_used": weights_used,
            "drop_mask": drop_mask,
            "ctx_merged": ctx_merged,
            "cross": memory is not None,
        }
        return out, cache

    def backward(self, dout: np.ndarray, cache: dict) -> tuple[np.ndarray, dict | None, dict]:
        """Returns ``(dx, dmemory_or_None, grads)``."""
        x = cache["x"]
        source = cache["source"]
        qh, kh, vh = cache["qh"], cache["kh"], cache["vh"]
        weights = cache["weights"]
        weights_used = cache["weights_used"]
        ctx_merged = cache["ctx_merged"]
        b, tq, d = dout.shape
        scale = 1.0 / np.sqrt(self.d_head)

        dWo = ctx_merged.reshape(-1, d).T @ dout.reshape(-1, d)
        dbo = dout.sum(axis=(0, 1))
        dctx = split_heads(dout @ self.Wo.T, self.n_heads)

        # Through the weighted sum: ctx = A_drop V.
        dA_used = dctx @ np.swapaxes(vh, -1, -2)
        dvh = np.swapaxes(weights_used, -1, -2) @ dctx
        dA = dropout_backward(dA_used, cache["drop_mask"])

        # Through the softmax.  Each row of A sums to 1, so the gradient has to
        # be projected off the all-ones direction; that is the subtraction.
        dS = weights * (dA - (dA * weights).sum(axis=-1, keepdims=True)) * scale
        dqh = dS @ kh
        dkh = np.swapaxes(dS, -1, -2) @ qh

        dq = merge_heads(dqh)
        dk = merge_heads(dkh)
        dv = merge_heads(dvh)

        x_flat = x.reshape(-1, d)
        src_flat = source.reshape(-1, d)
        dWq = x_flat.T @ dq.reshape(-1, d)
        dWk = src_flat.T @ dk.reshape(-1, d)
        dWv = src_flat.T @ dv.reshape(-1, d)
        dbq = dq.sum(axis=(0, 1))
        dbk = dk.sum(axis=(0, 1))
        dbv = dv.sum(axis=(0, 1))

        dx = dq @ self.Wq.T
        dsource = dk @ self.Wk.T + dv @ self.Wv.T
        if cache["cross"]:
            dmemory = dsource
        else:
            dx = dx + dsource
            dmemory = None

        grads = {
            f"{self.prefix}.Wq": dWq,
            f"{self.prefix}.Wk": dWk,
            f"{self.prefix}.Wv": dWv,
            f"{self.prefix}.Wo": dWo,
            f"{self.prefix}.bq": dbq,
            f"{self.prefix}.bk": dbk,
            f"{self.prefix}.bv": dbv,
            f"{self.prefix}.bo": dbo,
        }
        return dx, dmemory, grads
