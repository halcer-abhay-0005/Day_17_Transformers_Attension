"""Model tests: shapes, causal isolation, permutation behaviour, persistence."""

from __future__ import annotations

import numpy as np
import pytest

from attn_lab.model import AttentionTagger, CharTransformer
from attn_lab.probe import permutation_check
from attn_lab.train import TrainConfig, save_run, load_run


def tiny_lm(seed: int = 0) -> CharTransformer:
    return CharTransformer(vocab=7, d_model=8, n_heads=2, n_layers=1, block=6, d_ff=16, seed=seed)


def test_forward_shapes():
    model = tiny_lm()
    ids = np.zeros((3, 6), dtype=np.int32)
    logits, cache = model.forward(ids)
    assert logits.shape == (3, 6, 7)
    assert cache["enc"]["blocks"][0]["c_attn"]["weights"].shape == (3, 2, 6, 6)


def test_causal_mask_prevents_future_leakage():
    model = tiny_lm()
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 7, size=(1, 6))
    changed = ids.copy()
    changed[0, -1] = (changed[0, -1] + 3) % 7
    a, _ = model.forward(ids)
    b, _ = model.forward(changed)
    # Positions before the last token cannot see it.
    np.testing.assert_allclose(a[0, :-1], b[0, :-1], atol=1e-12)
    # The last position can.
    assert not np.allclose(a[0, -1], b[0, -1])


def test_bidirectional_read_does_see_the_future():
    model = tiny_lm()
    rng = np.random.default_rng(1)
    ids = rng.integers(0, 7, size=(1, 6))
    changed = ids.copy()
    changed[0, -1] = (changed[0, -1] + 3) % 7
    a, _ = model.forward(ids, causal=False)
    b, _ = model.forward(changed, causal=False)
    assert not np.allclose(a[0, 0], b[0, 0])


def test_gradients_match_central_differences():
    rng = np.random.default_rng(2)
    model = tiny_lm(seed=2)
    ids = rng.integers(0, 7, size=(2, 5))
    targets = rng.integers(0, 7, size=(2, 5))
    mask = np.ones((2, 5), dtype=np.float32)
    loss, grads, _ = model.loss_and_grad(ids, targets, mask)
    assert np.isfinite(loss)
    for name, p in model.params().items():
        for _ in range(2):
            idx = tuple(int(rng.integers(0, s)) for s in p.shape)
            old = p[idx]
            p[idx] = old + 1e-6
            plus = model.loss_and_grad(ids, targets, mask)[0]
            p[idx] = old - 1e-6
            minus = model.loss_and_grad(ids, targets, mask)[0]
            p[idx] = old
            numeric = (plus - minus) / 2e-6
            assert abs(numeric - grads[name][idx]) < 1e-6, name


def test_positional_embeddings_break_permutation_equivariance():
    model = AttentionTagger(vocab=8, d_model=16, n_heads=2, block=12, causal=False, seed=0)
    ids = np.arange(12, dtype=np.int32)[None, :] % 8
    check = permutation_check(model, ids, seed=3)
    assert check["max_abs_diff_without_positions"] < 1e-10
    assert check["max_abs_diff_with_positions"] > 1e-4


def test_sequence_longer_than_block_raises():
    model = tiny_lm()
    with pytest.raises(ValueError):
        model.forward(np.zeros((1, 7), dtype=np.int32))


def test_save_load_roundtrip(tmp_path):
    model = tiny_lm(seed=4)
    cfg = TrainConfig(epochs=1, seed=4)
    save_run(model, cfg, tmp_path / "tiny", extra={"note": "roundtrip"})
    loaded, meta = load_run(tmp_path / "tiny")
    assert meta["note"] == "roundtrip"
    ids = np.arange(12, dtype=np.int32).reshape(2, 6) % 7
    np.testing.assert_allclose(model.forward(ids)[0], loaded.forward(ids)[0], atol=1e-12)


def test_dropout_is_off_at_evaluation_and_on_during_training():
    model = tiny_lm(seed=5)
    model.dropout = 0.5
    ids = np.arange(12, dtype=np.int32).reshape(2, 6) % 7
    np.testing.assert_allclose(model.forward(ids)[0], model.forward(ids)[0], atol=0.0)
    rng = np.random.default_rng(0)
    a, _ = model.forward(ids, training=True, rng=rng)
    b, _ = model.forward(ids, training=True, rng=np.random.default_rng(0))
    np.testing.assert_allclose(a, b, atol=0.0)
    c, _ = model.forward(ids, training=True, rng=np.random.default_rng(1))
    assert not np.allclose(a, c)
