"""Small probes for attention: entropy, distance, permutation behaviour.

These are not training code. They answer questions that a loss curve cannot:

* is a head doing something close to a lookup (low entropy) or averaging the
  whole sequence (high entropy)?
* does attention prefer nearby tokens, and how does that change with depth?
* if positional information is removed, does the encoder become exactly
  permutation-equivariant?  It should, and "exactly" is testable to 1e-12.
"""

from __future__ import annotations

import numpy as np

from .attention import attention_entropy


def head_summary(weights: np.ndarray) -> dict:
    """Summarise attention weights with shape (..., Tq, Tk).

    ``expected_distance`` is the attention-weighted mean of ``|q - k|`` in
    tokens.  For a causal head the minimum possible value is 0 (all mass on the
    diagonal) and the maximum is about ``T/3`` (uniform over the prefix).
    """
    w = np.asarray(weights, dtype=np.float64)
    t = w.shape[-1]
    ent = attention_entropy(w)
    idx = np.arange(t)
    dist = np.abs(idx[:, None] - idx[None, :]).astype(np.float64)
    expected = (w * dist).sum(axis=-1)
    diag = np.diagonal(w, axis1=-2, axis2=-1)
    return {
        "entropy": float(ent.mean()),
        "entropy_max": float(np.log(t)),
        "max_weight": float(w.max(axis=-1).mean()),
        "expected_distance": float(expected.mean()),
        "self_weight": float(diag.mean()),
        "first_token_weight": float(w[..., 0].mean()),
        "rows": int(np.prod(w.shape[:-2])),
    }


def layer_table(weights_by_layer: list[np.ndarray]) -> list[dict]:
    """One row per (layer, head), averaged over the batch."""
    rows = []
    for layer, weights in enumerate(weights_by_layer):
        w = np.asarray(weights)
        if w.ndim == 3:  # (H, T, T) -> add a batch axis
            w = w[None]
        for head in range(w.shape[1]):
            row = head_summary(w[:, head])
            row.update({"layer": layer, "head": head})
            rows.append(row)
    return rows


def permutation_check(model, ids: np.ndarray, seed: int = 0) -> dict:
    """Compare ``f(perm(x))`` with ``perm(f(x))`` with and without positions.

    Requires a bidirectional model: with a causal mask, permuting the input
    changes which tokens are visible and equivariance is not expected.  The
    positional embedding is switched off in place and restored afterwards; no
    weights are changed.
    """
    rng = np.random.default_rng(seed)
    t = ids.shape[1]
    perm = rng.permutation(t)
    original = model.use_positional

    model.use_positional = False
    h = model.hidden(ids)
    hp = model.hidden(ids[:, perm])
    diff_off = float(np.abs(hp[0] - h[0][perm]).max())

    model.use_positional = True
    h = model.hidden(ids)
    hp = model.hidden(ids[:, perm])
    diff_on = float(np.abs(hp[0] - h[0][perm]).max())
    model.use_positional = original
    return {
        "tokens": int(t),
        "max_abs_diff_without_positions": diff_off,
        "max_abs_diff_with_positions": diff_on,
        "hidden_scale": float(np.abs(h).max()),
        "permutation": [int(i) for i in perm],
    }


def positional_ablation(model, windows, evaluate) -> dict:
    """Evaluate a trained LM with and without its learned position table.

    This is an ablation at inference time, not a retrain.  A large jump in bits
    per character says the model is using position; it does not say the
    architecture could not work without it (a bag-of-characters model would
    simply learn a different function).
    """
    original = model.use_positional
    model.use_positional = True
    with_pos = evaluate(model, windows)
    model.use_positional = False
    without_pos = evaluate(model, windows)
    model.use_positional = original
    return {"with_positions": with_pos, "without_positions": without_pos}


def attention_map(model, vocab, text: str, layer: int = 0, head: int = 0, causal: bool = True) -> dict:
    """Attention matrix for a short string, for plotting or a markdown table."""
    ids = vocab.encode(text)[: model.block][None, :]
    weights = model.attention_weights(ids, layer=layer, causal=causal)[0, head]
    return {
        "text": text[: ids.shape[1]],
        "tokens": [vocab.itos[int(i)] for i in ids[0]],
        "weights": weights,
        "entropy": float(attention_entropy(weights).mean()),
    }
