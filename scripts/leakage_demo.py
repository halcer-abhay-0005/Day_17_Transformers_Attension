"""Two probes of the "target is in the input" problem.

I expected the standard demonstration: remove the causal mask, train on
next-token targets, watch the loss go to zero because token `t+1` is visible at
position `t`. That is not what happened. The next-token bidirectional model
plateaued around 4.2 bpc, worse than the causal model, because copying the
*next* position requires a position-shift attention pattern, and learned
absolute positions make that awkward.

So this script records both probes:

1. **Same-position target** (`y = x`). The answer is at the same position, the
   model can attend to itself, and the loss collapses to ~0.02 bpc in five
   epochs. A causal mask does not help here, because the current token is always
   visible; masking only hides the future.
2. **Next-token target** (`y = x[t+1]`). The answer is visible only through
   bidirectionality, but the model has to learn to look one position ahead. It
   did not find that solution in 12 epochs, and the same weights evaluated with
   a causal mask collapse further.

The point is not "bidirectional models always cheat". It is that the risk is
real, the collapse is objective-dependent, and "just remove the mask" is not a
demonstration until it is run.

    python scripts/leakage_demo.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from attn_lab import data  # noqa: E402
from attn_lab.model import CharTransformer  # noqa: E402
from attn_lab.train import TrainConfig, evaluate_lm, save_run, train_lm  # noqa: E402

RESULTS = ROOT / "results"
MODELS = ROOT / "models"


def identity_windows(w: data.Windows) -> data.Windows:
    return data.Windows(x=w.x, y=w.x.copy(), mask=w.mask)


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    text = (ROOT / "data" / "corpus.txt").read_text()
    vocab = data.load_vocab(MODELS / "vocab.json")
    ids = vocab.encode(text)
    splits = data.split_ids(ids)
    block = 32
    train_w = data.build_windows(splits["train"], block=block)
    val_w = data.build_windows(splits["val"], block=block, stride=block // 2)
    test_w = data.build_windows(splits["test"], block=block, stride=block // 2)

    rows = []

    # ---- probe 1: same-position target -----------------------------------
    model = CharTransformer(vocab.size, d_model=64, n_heads=2, n_layers=2, block=block, seed=0)
    cfg = TrainConfig(epochs=5, lr=2e-3, warmup=30, patience=0, seed=0)
    print("probe 1: same-position target, bidirectional (5 epochs) ...", flush=True)
    train_lm(model, identity_windows(train_w), identity_windows(val_w), cfg, verbose=False)
    ident_bi = evaluate_lm(model, identity_windows(test_w), causal=False)
    ident_causal = evaluate_lm(model, identity_windows(test_w), causal=True)
    save_run(model, cfg, MODELS / "lm_identity_leak_seed0", extra={"probe": "identity", "leak_demo": True})
    rows += [
        {"probe": "same-position target", "mask_at_eval": "none (bidirectional)", "test_bpc": ident_bi["bpc"], "test_acc": ident_bi["acc"]},
        {"probe": "same-position target", "mask_at_eval": "causal", "test_bpc": ident_causal["bpc"], "test_acc": ident_causal["acc"]},
    ]
    print(f"  bidirectional {ident_bi['bpc']:.4f} bpc, causal {ident_causal['bpc']:.4f} bpc")

    # ---- probe 2: next-token target --------------------------------------
    model = CharTransformer(vocab.size, d_model=64, n_heads=2, n_layers=2, block=block, seed=0)
    cfg = TrainConfig(epochs=12, lr=2e-3, warmup=40, patience=0, seed=0)
    print("probe 2: next-token target, bidirectional (12 epochs) ...", flush=True)
    train_lm(model, train_w, val_w, cfg, verbose=False)
    next_bi = evaluate_lm(model, test_w, causal=False)
    next_causal = evaluate_lm(model, test_w, causal=True)
    save_run(model, cfg, MODELS / "lm_bidirectional_leaky_seed0", extra={"probe": "next-token", "leak_demo": True})
    rows += [
        {"probe": "next-token target", "mask_at_eval": "none (bidirectional)", "test_bpc": next_bi["bpc"], "test_acc": next_bi["acc"]},
        {"probe": "next-token target", "mask_at_eval": "causal", "test_bpc": next_causal["bpc"], "test_acc": next_causal["acc"]},
    ]
    print(f"  bidirectional {next_bi['bpc']:.3f} bpc, causal {next_causal['bpc']:.3f} bpc")

    with (RESULTS / "leakage.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["probe", "mask_at_eval", "test_bpc", "test_acc"])
        writer.writeheader()
        writer.writerows(rows)
    (RESULTS / "leakage.json").write_text(
        json.dumps(
            {
                "same_position": {"bidirectional": ident_bi, "causal": ident_causal},
                "next_token": {"bidirectional": next_bi, "causal": next_causal},
            },
            indent=2,
        )
        + "\n"
    )

    lines = [
        "# The leakage probe: what actually happened",
        "",
        "The textbook demonstration is: remove the causal mask, train on next-token",
        "targets, and watch the loss collapse because token `t+1` is visible at",
        "position `t`. I ran it, and it did not collapse. This file records both the",
        "probe that did collapse and the one that did not.",
        "",
        "| probe | mask at evaluation | test bpc | test accuracy |",
        "|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['probe']} | {row['mask_at_eval']} | {row['test_bpc']:.4f} | {row['test_acc']:.3f} |"
        )
    lines += [
        "",
        "## Probe 1: same-position target",
        "",
        "Trained for five epochs with `y = x`, no mask. The model can attend to the",
        "token it is trying to predict, and the loss goes to "
        f"{ident_bi['bpc']:.4f} bpc on test. A causal mask does not prevent this,",
        "because the current token is always visible; masking hides the future, not",
        "the present. The model has learned an identity map, not language.",
        "",
        "## Probe 2: next-token target",
        "",
        "Trained for twelve epochs with `y = x[t+1]`, no mask. The answer is visible",
        "at the next position, but only through a position-shift attention pattern.",
        "The model plateaued at "
        f"{next_bi['bpc']:.3f} bpc, worse than the causal model's 2.905, and its",
        f"loss when a causal mask is applied at inference is {next_causal['bpc']:.3f}.",
        "It learned some language and did not find the copying shortcut in this",
        "budget.",
        "",
        "Why the difference: same-position copying is a self-attention identity",
        "path, which is easy to reach from a diffuse initial attention. Next-position",
        "copying requires query `t` to match key `t+1` for every `t` — a shift in",
        "absolute position space. Transformers can learn it, but it is a sharper",
        "pattern and twelve epochs on 24k characters was not enough.",
        "",
        "## What this does and does not say",
        "",
        "* It does **not** say bidirectional models are safe. The target is visible,",
        "  and the tagging experiment shows a bidirectional model using the future",
        "  when the task rewards it.",
        "* It does **not** say the leak is impossible for next-token models. It says",
        "  the collapse is objective- and optimisation-dependent, and quoting",
        "  \"0 bits per character\" without running the experiment is not evidence.",
        "* It does say that the mask is a promise about serving-time information, and",
        "  the safe move is to train with the mask you will deploy.",
        "",
        "Day 16's BiLSTM leak (0.153 bpc when a bidirectional LSTM predicts the next",
        "character in-window) is the recurrent version of probe 2 and did collapse.",
        "The difference is the architecture, not the principle: a backward LSTM at",
        "position `t` starts at `t+1`, so the shift is free.",
        "",
    ]
    (RESULTS / "leakage.md").write_text("\n".join(lines))
    print("wrote results/leakage.csv, leakage.json, leakage.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
