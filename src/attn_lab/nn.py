"""Numerical primitives: softmax, layer norm, GELU, cross-entropy, Adam.

Everything is float64 by default. A 100k-parameter model on 24k characters does
not need float32 speed, and float64 makes the finite-difference gradient checks
believable -- with float32 the checks bottom out around 1e-3 and cannot tell a
subtle bug from rounding.
"""

from __future__ import annotations

import numpy as np

NEG_INF = -1e9


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax that returns zeros for a fully masked row.

    A fully masked row should not happen (every query can always see itself),
    but a row whose maximum is at the mask floor is unambiguously "nothing
    visible", so it is zeroed rather than turned into a uniform distribution by
    the max-subtraction trick. A zero row fails a ``sum == 1`` check loudly,
    which is the point.
    """
    zmax = z.max(axis=axis, keepdims=True)
    fully_masked = zmax <= NEG_INF / 2.0
    shifted = z - zmax
    e = np.exp(shifted)
    e = np.where(fully_masked, 0.0, e)
    denom = e.sum(axis=axis, keepdims=True)
    return e / np.where(denom == 0.0, 1.0, denom)


def log_softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))


def layer_norm_forward(
    x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple]:
    """Normalise the last axis, then scale and shift.

    ``x`` is (..., D).  The cache keeps ``xhat`` and ``inv_std``; both are
    needed by the backward pass and neither can be recovered cheaply from ``y``.
    """
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv_std
    y = xhat * g + b
    return y, (xhat, inv_std, g)


def layer_norm_backward(dy: np.ndarray, cache: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backward for :func:`layer_norm_forward`.

    Derivation, with ``m = xhat * g``::

        dxhat = dy * g
        dx = inv_std/D * (D*dxhat - sum(dxhat) - xhat*sum(dxhat*xhat))

    The two sums are over the feature axis and are what couple the gradient of
    one feature to every other feature in the same position.
    """
    xhat, inv_std, g = cache
    d = dy.shape[-1]
    dg = (dy * xhat).reshape(-1, d).sum(axis=0)
    db = dy.reshape(-1, d).sum(axis=0)
    dxhat = dy * g
    dx = (inv_std / d) * (
        d * dxhat
        - dxhat.sum(axis=-1, keepdims=True)
        - xhat * (dxhat * xhat).sum(axis=-1, keepdims=True)
    )
    return dx, dg, db


_GELU_C = float(np.sqrt(2.0 / np.pi))


def gelu_forward(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """GELU, tanh approximation (the one GPT-2 uses).

    ``0.5*x*(1 + tanh(c*(x + 0.044715*x^3)))``.  The cache is just ``x``; the
    derivative below is written out rather than autodiffed.
    """
    u = _GELU_C * (x + 0.044715 * x**3)
    t = np.tanh(u)
    return 0.5 * x * (1.0 + t), x


def gelu_backward(dy: np.ndarray, x: np.ndarray) -> np.ndarray:
    u = _GELU_C * (x + 0.044715 * x**3)
    t = np.tanh(u)
    du = _GELU_C * (1.0 + 3.0 * 0.044715 * x**2)
    return dy * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * du)


def masked_cross_entropy(
    logits: np.ndarray, y: np.ndarray, mask: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Mean token cross-entropy over positions where ``mask > 0`` and ``y >= 0``.

    Returns ``(loss, dlogits, probs)``.  ``dlogits`` is already divided by the
    number of valid tokens, so the caller can backpropagate it directly.
    """
    b, t, v = logits.shape
    flat = logits.reshape(-1, v)
    probs = softmax(flat)
    y_flat = y.reshape(-1)
    m_flat = mask.reshape(-1)
    valid = (m_flat > 0) & (y_flat >= 0)
    denom = max(float(valid.sum()), 1.0)
    safe_y = np.where(valid, y_flat, 0)
    picked = probs[np.arange(len(y_flat)), safe_y]
    loss = float(-np.sum(np.log(np.clip(picked[valid], 1e-12, 1.0))) / denom)
    dlogits = probs.copy()
    dlogits[np.arange(len(y_flat)), safe_y] -= 1.0
    dlogits[~valid] = 0.0
    dlogits /= denom
    return loss, dlogits.reshape(b, t, v), probs.reshape(b, t, v)


def accuracy(logits: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    pred = logits.argmax(axis=-1)
    valid = (mask > 0) & (y >= 0)
    if valid.sum() == 0:
        return float("nan")
    return float((pred[valid] == y[valid]).mean())


def count_params(params: dict[str, np.ndarray]) -> int:
    return int(sum(p.size for p in params.values()))


def dropout_forward(
    x: np.ndarray, p: float, rng: np.random.Generator | None, training: bool
) -> tuple[np.ndarray, np.ndarray | None]:
    """Inverted dropout. Returns the mask so backward can reuse it.

    ``p=0`` and evaluation are the same code path: no mask, no scaling.  The
    mask is kept rather than regenerated because a second draw would silently
    decorrelate the gradient from the forward pass.
    """
    if not training or p <= 0.0:
        return x, None
    if rng is None:
        raise ValueError("dropout needs an rng during training")
    mask = (rng.random(x.shape) >= p).astype(np.float64) / (1.0 - p)
    return x * mask, mask


def dropout_backward(dy: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    return dy if mask is None else dy * mask



class Adam:
    """Adam with bias correction, a settable learning rate and optional
    decoupled weight decay (AdamW).

    The decay is applied to the parameter directly, not added to the gradient.
    For a small model on 24k characters that distinction matters: L2-in-the-
    gradient interacts with adaptive scaling, and the whole reason to decay here
    is to keep the embeddings from growing while the loss is already flat.
    """

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 3e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for k, p in params.items():
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            m_hat = self.m[k] / (1 - b1**self.t)
            v_hat = self.v[k] / (1 - b2**self.t)
            if self.weight_decay:
                p -= self.lr * self.weight_decay * p
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def clip_grads(grads: dict[str, np.ndarray], max_norm: float) -> tuple[float, bool]:
    """Scale all gradients by one global factor. Returns (pre-clip norm, clipped)."""
    total = float(np.sqrt(sum(float((g * g).sum()) for g in grads.values())))
    if max_norm > 0 and total > max_norm:
        scale = max_norm / total
        for g in grads.values():
            g *= scale
        return total, True
    return total, False


def warmup_cosine_lr(step: int, total: int, base_lr: float, warmup: int, floor: float = 0.1) -> float:
    """Linear warmup, then cosine decay to ``floor * base_lr``.

    Transformers with post-LN are sensitive to a large first step; pre-LN is
    more forgiving, but a short warmup still removes the epoch-1 loss spike.
    """
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return base_lr * (floor + (1.0 - floor) * 0.5 * (1.0 + np.cos(np.pi * progress)))
