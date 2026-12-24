"""Train character-level Transformers, one checkpoint per config and seed.

    python scripts/train_lm.py --epochs 30 --seeds 0,1,2

Two widths are trained on purpose: ``d_model=64`` is the main model, and
``d_model=32`` lands at ~31k parameters, close to Day 16's 28.9k GRU.  Without
that second row, "the Transformer beat the GRU" would only mean "a model with
four times the parameters beat the GRU".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from attn_lab import data  # noqa: E402
from attn_lab.model import CharTransformer  # noqa: E402
from attn_lab.nn import count_params  # noqa: E402
from attn_lab.train import (  # noqa: E402
    TrainConfig,
    evaluate_lm,
    history_to_rows,
    save_run,
    train_lm,
)

DEFAULT_CONFIGS = "d64:64:2:2:32,d32:32:2:2:32"


def parse_configs(spec: str) -> list[dict]:
    out = []
    for chunk in spec.split(","):
        name, d_model, layers, heads, block = chunk.split(":")
        out.append(
            {
                "name": name,
                "d_model": int(d_model),
                "n_layers": int(layers),
                "n_heads": int(heads),
                "block": int(block),
            }
        )
    return out


def plot_curves(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=140)
    colors = {"d64": "#1f77b4", "d32": "#d62728"}
    for name in sorted({r["config"] for r in rows}):
        subset = [r for r in rows if r["config"] == name]
        seeds = sorted({r["seed"] for r in subset})
        epochs = sorted({r["epoch"] for r in subset})
        index = {e: i for i, e in enumerate(epochs)}
        val = np.full((len(seeds), len(epochs)), np.nan)
        train = np.full((len(seeds), len(epochs)), np.nan)
        for i, seed in enumerate(seeds):
            for r in subset:
                if r["seed"] == seed:
                    val[i, index[r["epoch"]]] = r["val_loss"] / np.log(2)
                    train[i, index[r["epoch"]]] = r["train_loss"] / np.log(2)
        color = colors.get(name, None)
        # Seeds stop at different epochs; nan-aware reductions keep the mean
        # honest instead of padding the shorter runs with their last value.
        axes[0].plot(epochs, np.nanmean(val, axis=0), label=f"{name} val", color=color)
        axes[0].fill_between(epochs, np.nanmin(val, axis=0), np.nanmax(val, axis=0), alpha=0.15, color=color)
        axes[1].plot(epochs, np.nanmean(train, axis=0), label=f"{name} train", color=color, linestyle="--")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("validation bits per character")
    axes[0].set_title("Validation")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("training bits per character")
    axes[1].set_title("Train (mean over seeds)")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--configs", default=DEFAULT_CONFIGS)
    ap.add_argument("--corpus", default=str(ROOT / "data" / "corpus.txt"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    model_dir = Path(args.models)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    text = Path(args.corpus).read_text()
    vocab = data.Vocab.from_text(text)
    data.save_vocab(vocab, model_dir / "vocab.json")
    ids = vocab.encode(text)
    splits = data.split_ids(ids)
    seeds = [int(s) for s in args.seeds.split(",")]
    configs = parse_configs(args.configs)
    print(f"corpus {len(text)} chars, vocab {vocab.size}, splits "
          f"{ {k: len(v) for k, v in splits.items()} }", flush=True)

    all_rows: list[dict] = []
    summary: list[dict] = []
    for cfg in configs:
        block = cfg["block"]
        train_w = data.build_windows(splits["train"], block=block)
        val_w = data.build_windows(splits["val"], block=block, stride=block // 2)
        test_w = data.build_windows(splits["test"], block=block, stride=block // 2)
        print(
            f"\n== {cfg['name']}: d={cfg['d_model']} L={cfg['n_layers']} "
            f"H={cfg['n_heads']} T={block} | windows {len(train_w)}/{len(val_w)}/{len(test_w)}",
            flush=True,
        )
        for seed in seeds:
            model = CharTransformer(
                vocab.size,
                d_model=cfg["d_model"],
                n_heads=cfg["n_heads"],
                n_layers=cfg["n_layers"],
                block=block,
                seed=seed,
                dropout=args.dropout,
            )
            tcfg = TrainConfig(
                epochs=args.epochs,
                batch_size=args.batch,
                lr=args.lr,
                warmup=args.warmup,
                patience=args.patience,
                seed=seed,
                dropout=args.dropout,
                weight_decay=args.weight_decay,
            )
            print(f"-- seed {seed} ({count_params(model.params())} params)", flush=True)
            hist = train_lm(model, train_w, val_w, tcfg)
            val = evaluate_lm(model, val_w)
            test = evaluate_lm(model, test_w)
            stem = f"lm_transformer_d{cfg['d_model']}_L{cfg['n_layers']}_seed{seed}"
            meta = save_run(
                model,
                tcfg,
                model_dir / stem,
                extra={
                    "val": val,
                    "test": test,
                    "best_epoch": hist.best_epoch,
                    "stopped_early": hist.stopped_early,
                    "seconds": hist.seconds,
                    "stem": stem,
                },
            )
            rows = history_to_rows(hist, model.config(), seed)
            for row in rows:
                row["config"] = cfg["name"]
                row["stem"] = stem
            all_rows.extend(rows)
            summary.append(
                {
                    "stem": stem,
                    "config": cfg["name"],
                    "d_model": cfg["d_model"],
                    "n_layers": cfg["n_layers"],
                    "n_heads": cfg["n_heads"],
                    "block": block,
                    "seed": seed,
                    "params": meta["params"],
                    "best_epoch": hist.best_epoch,
                    "epochs_run": len(hist.epoch),
                    "val_bpc": val["bpc"],
                    "val_acc": val["acc"],
                    "test_bpc": test["bpc"],
                    "test_ppl": test["ppl"],
                    "test_acc": test["acc"],
                    "seconds": hist.seconds,
                    "stopped_early": hist.stopped_early,
                }
            )
            print(
                f"   {stem}: val {val['bpc']:.3f} bpc, test {test['bpc']:.3f} bpc, "
                f"{hist.seconds:.0f}s, best epoch {hist.best_epoch}",
                flush=True,
            )

    import csv

    with (out_dir / "lm_runs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    with (out_dir / "lm_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    plot_curves(all_rows, out_dir / "lm_curves.png")

    lines = [
        "# Transformer runs",
        "",
        "Each row is one checkpoint. `val_bpc` is the early-stopping criterion;",
        "`test_bpc` was computed once, after training, and did not pick anything.",
        "",
        "| checkpoint | params | best epoch | val bpc | test bpc | test acc | seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in summary:
        lines.append(
            f"| `{row['stem']}` | {row['params']:,} | {row['best_epoch']} | "
            f"{row['val_bpc']:.3f} | {row['test_bpc']:.3f} | {row['test_acc']:.3f} | {row['seconds']:.0f} |"
        )
    (out_dir / "lm_summary.md").write_text("\n".join(lines) + "\n")
    (out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "corpus_chars": len(text),
                "vocab": vocab.size,
                "splits": {k: int(len(v)) for k, v in splits.items()},
                "epochs": args.epochs,
                "batch": args.batch,
                "lr": args.lr,
                "warmup": args.warmup,
                "dropout": args.dropout,
                "weight_decay": args.weight_decay,
                "seeds": seeds,
                "configs": configs,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nwrote {out_dir/'lm_runs.csv'}, lm_summary.csv, lm_curves.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
