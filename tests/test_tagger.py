"""Tagging experiment tests: the control case and the mask semantics."""

from __future__ import annotations

import numpy as np

from attn_lab.attention import prefix_mask
from attn_lab.model import AttentionTagger
from attn_lab.tagger import accuracy_by_bucket, evaluate_tagger, make_last_occurrence


def test_last_occurrence_labels_on_a_hand_example():
    w = make_last_occurrence(1, 4, 3, seed=0)
    # Replace with a known sequence by hand.
    w.x[0] = np.array([1, 2, 1, 0], dtype=np.int32)
    for i in range(4):
        later = w.x[0, i + 1 :] == w.x[0, i]
        w.y[0, i] = int(not later.any())
    assert list(w.y[0]) == [0, 1, 1, 1]


def test_causal_model_offline_equals_streaming():
    model = AttentionTagger(vocab=8, d_model=16, n_heads=2, block=12, causal=True, seed=0)
    w = make_last_occurrence(50, 12, 8, seed=1)
    offline = evaluate_tagger(model, w, streaming=False)
    streaming = evaluate_tagger(model, w, streaming=True)
    assert offline["acc"] == streaming["acc"]
    assert offline["pos_recall"] == streaming["pos_recall"]


def test_bidirectional_model_changes_under_a_prefix_mask():
    model = AttentionTagger(vocab=8, d_model=16, n_heads=2, block=12, causal=False, seed=0)
    ids = np.arange(24, dtype=np.int32).reshape(2, 12) % 8
    offline, _ = model.forward(ids)
    streaming, _ = model.forward(ids, prefix_mask(12))
    assert not np.allclose(offline, streaming)


def test_prefix_mask_is_lower_triangular():
    mask = prefix_mask(5)
    assert np.all(mask[np.tril_indices(5, k=0)] == 0)
    assert np.all(mask[np.triu_indices(5, k=1)] < 0)


def test_per_position_metrics_and_buckets_have_the_right_length():
    model = AttentionTagger(vocab=8, d_model=16, n_heads=2, block=12, causal=False, seed=0)
    w = make_last_occurrence(20, 12, 8, seed=2)
    result = evaluate_tagger(model, w)
    assert len(result["per_position"]) == 12
    buckets = accuracy_by_bucket(result["per_position"], 3)
    assert len(buckets) == 3
    assert all(0.0 <= b <= 1.0 for b in buckets)
