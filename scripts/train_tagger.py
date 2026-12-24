"""Causal vs bidirectional attention on the Day 16 last-occurrence task.

    python scripts/train_tagger.py

Four checkpoints: {causal, bidirectional} x 2 seeds.  Each is evaluated twice:
with the mask it was trained under, and with a prefix mask (streaming).  For the
causal model the two rows must be identical; that is the control, and it is
asserted in ``tests/test_tagger.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from attn_lab import probe  # noqa: E402
from attn_lab.model import AttentionTagger  # noqa: E402
from attn_lab.tagger import (  # noqa: E402
    TaggerConfig,
    accuracy_by_bucket,
    evaluate_tagger,
    make_last_occurrence,
    save_tagger,
    train_tagger,
)

RESULTS = ROOT / "results"
MODELS = ROOT / "models"


def plot_masks(bidirectional: AttentionTagger, causal: AttentionTagger, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sample = make_last_occurrence(1, 24, 8, seed=7)
    ids = sample.x
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), dpi=150)
    panels = [
        ("bidirectional, offline", bidirectional, None),
        ("bidirectional, streaming", bidirectional, "prefix"),
        ("causal", causal, None),
    ]
    from attn_lab.attention import prefix_mask

    for ax, (title, model, mode) in zip(axes, panels):
        mask = prefix_mask(ids.shape[1]) if mode == "prefix" else None
        _, cache = model.forward(ids, mask)
        w = cache["block"]["c_attn"]["weights"][0, 0]
        ax.imshow(w, cmap="magma")
        ax.set_title(f"{title}\nentropy {probe.head_summary(w[None])['entropy']:.2f}", fontsize=8)
        ax.set_xlabel("key position")
        ax.set_ylabel("query position")
    fig.suptitle("Same weights, three masks (one sample, head 0)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--length", type=int, default=24)
    ap.add_argument("--symbols", type=int, default=8)
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    train_w = make_last_occurrence(4000, args.length, args.symbols, seed=0)
    val_w = make_last_occurrence(1000, args.length, args.symbols, seed=1)
    test_w = make_last_occurrence(1000, args.length, args.symbols, seed=2)
    majority = float(max(test_w.y.mean(), 1 - test_w.y.mean()))
    print(f"positives {test_w.y.mean():.3f}, majority accuracy {majority:.3f}", flush=True)

    rows = []
    models: dict[tuple[bool, int], AttentionTagger] = {}
    for causal in (False, True):
        label = "causal" if causal else "bidirectional"
        for seed in [int(s) for s in args.seeds.split(",")]:
            model = AttentionTagger(
                vocab=args.symbols,
                d_model=32,
                n_heads=2,
                block=args.length,
                causal=causal,
                seed=seed,
            )
            print(f"\n== {label} seed {seed} ({sum(p.size for p in model.params().values())} params)", flush=True)
            hist = train_tagger(model, train_w, val_w, TaggerConfig(epochs=args.epochs, seed=seed))
            offline = evaluate_tagger(model, test_w, streaming=False)
            streaming = evaluate_tagger(model, test_w, streaming=True)
            row = {
                "model": label,
                "seed": seed,
                "params": int(sum(p.size for p in model.params().values())),
                "val_acc": hist["val_acc"][-1],
                "offline_acc": offline["acc"],
                "offline_recall": offline["pos_recall"],
                "offline_precision": offline["pos_precision"],
                "streaming_acc": streaming["acc"],
                "streaming_recall": streaming["pos_recall"],
                "first_third_acc": accuracy_by_bucket(offline["per_position"])[0],
                "last_third_acc": accuracy_by_bucket(offline["per_position"])[-1],
            }
            rows.append(row)
            models[(causal, seed)] = model
            save_tagger(
                model,
                MODELS / f"tagger_{label}_seed{seed}",
                extra={"test": {"offline": offline, "streaming": streaming}, "history": hist},
            )
            print(
                f"   offline {offline['acc']:.3f} acc / {offline['pos_recall']:.3f} recall | "
                f"streaming {streaming['acc']:.3f} / {streaming['pos_recall']:.3f}",
                flush=True,
            )

    with (RESULTS / "tagging.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_masks(models[(False, 0)], models[(True, 0)], RESULTS / "attention_masks.png")

    by_model = {}
    for row in rows:
        by_model.setdefault(row["model"], []).append(row)
    lines = [
        "# Causal vs bidirectional attention",
        "",
        "Last-occurrence labelling: 24 symbols from an 8-symbol alphabet, label 1",
        "when the symbol never appears again later in the window. Positives are",
        f"{test_w.y.mean()*100:.1f}% of positions; majority-class accuracy is {majority:.3f}.",
        "",
        "| model | params | offline acc | offline recall | streaming acc | streaming recall |",
        "|---|---|---|---|---|---|",
    ]
    for name, group in by_model.items():
        params = group[0]["params"]
        lines.append(
            f"| {name} (mean of {len(group)}) | {params:,} | "
            f"{np.mean([r['offline_acc'] for r in group]):.3f} | "
            f"{np.mean([r['offline_recall'] for r in group]):.3f} | "
            f"{np.mean([r['streaming_acc'] for r in group]):.3f} | "
            f"{np.mean([r['streaming_recall'] for r in group]):.3f} |"
        )
    lines += [
        "",
        "Streaming keeps the trained weights and replaces the mask with a prefix",
        "mask. Because the model is one block deep, that is exactly the per-position",
        "causal computation, not an approximation.",
        "",
        "The causal model's offline and streaming rows are identical by construction;",
        "it never had access to the future to lose.",
        "",
        "![masks](../results/attention_masks.png)",
        "",
    ]
    (RESULTS / "tagging.md").write_text("\n".join(lines))
    (RESULTS / "tagging_summary.json").write_text(
        json.dumps({"majority": majority, "rows": rows}, indent=2) + "\n"
    )
    print(f"\nwrote results/tagging.csv, tagging.md, attention_masks.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
