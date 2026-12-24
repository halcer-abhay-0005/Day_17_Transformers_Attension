"""Window alignment and vocabulary tests.

Alignment is the one bug that makes a language model look good and predict
nothing, so it is tested directly rather than inferred from a loss curve.
"""

from __future__ import annotations

import numpy as np

from attn_lab import data


def test_target_is_next_token_and_last_position_is_masked():
    ids = np.arange(10, dtype=np.int32)
    w = data.build_windows(ids, block=4)
    first = w.x[0]
    assert list(first) == [0, 1, 2, 3]
    assert list(w.y[0]) == [1, 2, 3, 4]
    # Every window except the one that runs past the end has a full mask.
    assert w.mask[0].sum() == 4


def test_padding_never_contributes_to_the_loss():
    ids = np.arange(11, dtype=np.int32)
    w = data.build_windows(ids, block=4)
    last = len(w) - 1
    # Last window starts at 8, has 3 real tokens, so one pad on the right.
    assert w.x[last, -1] == data.PAD_ID
    assert w.mask[last, -1] == 0.0
    assert w.y[last, -1] == data.IGNORE


def test_all_real_targets_match_the_corpus():
    rng = np.random.default_rng(0)
    ids = rng.integers(2, 60, size=57, dtype=np.int32)
    w = data.build_windows(ids, block=8)
    for i in range(len(w)):
        for t in range(w.block):
            if w.mask[i, t] > 0:
                start = i * 8 + t
                assert w.y[i, t] == ids[start + 1]


def test_splits_are_contiguous_and_do_not_overlap():
    ids = np.arange(100, dtype=np.int32)
    sp = data.split_ids(ids)
    assert list(sp["train"]) == list(range(80))
    assert list(sp["val"]) == list(range(80, 90))
    assert list(sp["test"]) == list(range(90, 100))
    assert len(set(sp["train"]) & set(sp["test"])) == 0


def test_vocabulary_roundtrip_and_unknown_character():
    vocab = data.Vocab.from_text("abracadabra")
    assert vocab.itos[:2] == [data.PAD, data.UNK]
    encoded = vocab.encode("cab")
    assert vocab.decode(encoded) == "cab"
    assert int(vocab.encode("z")[0]) == data.UNK_ID
    assert data.Vocab.from_dict(vocab.to_dict()).size == vocab.size


def test_iter_batches_covers_every_window_once():
    ids = np.arange(100, dtype=np.int32)
    w = data.build_windows(ids, block=4)
    seen = []
    rng = np.random.default_rng(0)
    for x, _, _ in data.iter_batches(w, 7, rng, shuffle=True):
        seen.extend(x[:, 0].tolist())
    assert len(seen) == len(w)
    assert sorted(seen) == sorted(w.x[:, 0].tolist())
