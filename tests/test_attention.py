"""Attention tests: shapes, masking, and finite-difference gradients.

The gradient checks are the reason the backward pass is hand-written. They use
float64 and central differences, so an error at 1e-8 is visible.
"""

from __future__ import annotations

import numpy as np
import pytest

from attn_lab.attention import (
    MultiHeadAttention,
    attention_entropy,
    causal_mask,
    merge_heads,
    scaled_dot_product_attention,
    split_heads,
)
from attn_lab.block import TransformerDecoderBlock
from attn_lab.nn import NEG_INF, softmax


def test_scaled_dot_product_shapes_and_normalised_rows():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(2, 3, 4))
    k = rng.normal(size=(2, 5, 4))
    v = rng.normal(size=(2, 5, 6))
    out, weights = scaled_dot_product_attention(q, k, v)
    assert out.shape == (2, 3, 6)
    assert weights.shape == (2, 3, 5)
    np.testing.assert_allclose(weights.sum(-1), 1.0, atol=1e-12)


def test_causal_mask_blocks_every_future_key():
    t = 6
    mask = causal_mask(t)
    assert mask.shape == (t, t)
    upper = np.triu_indices(t, k=1)
    assert np.all(mask[upper] < 0)
    assert np.all(mask[np.tril_indices(t, k=0)] == 0)

    rng = np.random.default_rng(1)
    q = rng.normal(size=(1, 1, t, 4))
    k = rng.normal(size=(1, 1, t, 4))
    v = rng.normal(size=(1, 1, t, 4))
    _, weights = scaled_dot_product_attention(q, k, v, mask)
    upper = np.triu(np.ones((t, t), dtype=bool), k=1)
    assert np.all(weights[0, 0][upper] == 0.0)
    assert weights[0, 0, 0, 0] == pytest.approx(1.0)


def test_fully_masked_row_is_zero_not_nan():
    z = np.full((2, 3), NEG_INF)
    w = softmax(z)
    assert np.all(np.isfinite(w))
    np.testing.assert_allclose(w, 0.0)


def test_split_merge_heads_roundtrip():
    x = np.arange(2 * 3 * 8, dtype=float).reshape(2, 3, 8)
    heads = split_heads(x, 4)
    assert heads.shape == (2, 4, 3, 2)
    np.testing.assert_allclose(merge_heads(heads), x)


def test_attention_entropy_bounds():
    uniform = np.full((1, 1, 5, 5), 1 / 5)
    hard = np.zeros((1, 1, 5, 5))
    hard[..., 2] = 1.0
    assert float(attention_entropy(uniform).mean()) == pytest.approx(np.log(5))
    assert float(attention_entropy(hard).mean()) == pytest.approx(0.0, abs=1e-12)


def test_mha_matches_manual_attention_with_identity_projections():
    rng = np.random.default_rng(2)
    d, h = 8, 2
    layer = MultiHeadAttention(d, h, seed=0)
    layer.Wq = np.eye(d)
    layer.Wk = np.eye(d)
    layer.Wv = np.eye(d)
    layer.Wo = np.eye(d)
    layer.bq[:] = layer.bk[:] = layer.bv[:] = layer.bo[:] = 0.0
    x = rng.normal(size=(2, 4, d))
    out, _ = layer.forward(x)
    qh, kh, vh = split_heads(x, h), split_heads(x, h), split_heads(x, h)
    expected, _ = scaled_dot_product_attention(qh, kh, vh)
    np.testing.assert_allclose(out, merge_heads(expected), atol=1e-12)


def test_mha_gradient_check():
    rng = np.random.default_rng(3)
    d, h = 8, 2
    layer = MultiHeadAttention(d, h, seed=1)
    x = rng.normal(size=(2, 4, d))
    mask = causal_mask(4)
    upstream = rng.normal(size=(2, 4, d))

    def loss() -> float:
        out, _ = layer.forward(x, mask)
        return float((out * upstream).sum())

    out, cache = layer.forward(x, mask)
    _, _, grads = layer.backward(upstream, cache)
    for name, p in layer.params().items():
        for _ in range(2):
            idx = tuple(int(rng.integers(0, s)) for s in p.shape)
            old = p[idx]
            p[idx] = old + 1e-6
            plus = loss()
            p[idx] = old - 1e-6
            minus = loss()
            p[idx] = old
            numeric = (plus - minus) / 2e-6
            assert abs(numeric - grads[name][idx]) < 1e-6, name


def test_cross_attention_gradient_check():
    rng = np.random.default_rng(4)
    d = 8
    layer = MultiHeadAttention(d, 2, seed=2)
    x = rng.normal(size=(2, 3, d))
    memory = rng.normal(size=(2, 5, d))
    upstream = rng.normal(size=(2, 3, d))

    def loss() -> float:
        out, _ = layer.forward(x, None, memory)
        return float((out * upstream).sum())

    out, cache = layer.forward(x, None, memory)
    dx, dmemory, grads = layer.backward(upstream, cache)
    for name, p in layer.params().items():
        idx = tuple(int(rng.integers(0, s)) for s in p.shape)
        old = p[idx]
        p[idx] = old + 1e-6
        plus = loss()
        p[idx] = old - 1e-6
        minus = loss()
        p[idx] = old
        numeric = (plus - minus) / 2e-6
        assert abs(numeric - grads[name][idx]) < 1e-6, name
    # dmemory must be non-zero: cross-attention reads the encoder.
    assert np.abs(dmemory).max() > 1e-8


def test_decoder_block_shapes_and_gradient():
    rng = np.random.default_rng(5)
    block = TransformerDecoderBlock(8, 2, d_ff=16, seed=3)
    x = rng.normal(size=(2, 4, 8))
    memory = rng.normal(size=(2, 6, 8))
    upstream = rng.normal(size=(2, 4, 8))

    out, cache = block.forward(x, memory, causal_mask(4))
    assert out.shape == (2, 4, 8)
    assert cache["c_cross"]["weights"].shape == (2, 2, 4, 6)

    def loss() -> float:
        y, _ = block.forward(x, memory, causal_mask(4))
        return float((y * upstream).sum())

    dx, dmemory, grads = block.backward(upstream, cache)
    assert dx.shape == x.shape and dmemory.shape == memory.shape
    for name, p in block.params().items():
        idx = tuple(int(rng.integers(0, s)) for s in p.shape)
        old = p[idx]
        p[idx] = old + 1e-6
        plus = loss()
        p[idx] = old - 1e-6
        minus = loss()
        p[idx] = old
        numeric = (plus - minus) / 2e-6
        assert abs(numeric - grads[name][idx]) < 2e-6, name
