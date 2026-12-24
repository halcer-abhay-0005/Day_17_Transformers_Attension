"""Evaluate the trained Transformers, and write the figures the report uses.

    python scripts/evaluate_lm.py

Outputs: lm_metrics.json, lm_summary.md, baselines.csv, positional.csv,
generation_samples.md, attention_maps.png, attention_heads.csv, vs_day16.md.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from attn_lab import data, probe  # noqa: E402
from attn_lab.baselines import all_baselines  # noqa: E402
from attn_lab.metrics import summarise_sample  # noqa: E402
from attn_lab.sampling import generate  # noqa: E402
from attn_lab.train import evaluate_lm, load_run  # noqa: E402

PROMPTS = ["The Time Traveller ", "I saw the ", "The machine "]
TEMPERATURES = [0.3, 0.7, 1.0]
TOP_KS = [None, 8]


def read_summary(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def best_per_config(rows: list[dict]) -> list[dict]:
    out = {}
    for row in rows:
        key = row["config"]
        if key not in out or float(row["val_bpc"]) < float(out[key]["val_bpc"]):
            out[key] = row
    return [out[k] for k in sorted(out)]


def plot_attention(model, vocab, text: str, path: Path) -> list[dict]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ids = vocab.encode(text)[: model.block][None, :]
    layers = model.n_layers
    heads = model.n_heads
    fig, axes = plt.subplots(layers, heads, figsize=(3.2 * heads, 3.0 * layers), dpi=150, squeeze=False)
    rows = []
    for layer in range(layers):
        weights = model.attention_weights(ids, layer=layer)[0]
        for head in range(heads):
            w = weights[head]
            ax = axes[layer][head]
            ax.imshow(w, cmap="Blues", vmin=0, vmax=w.max())
            tokens = [vocab.itos[int(i)] for i in ids[0]]
            labels = [t if t.strip() else "space" for t in tokens]
            ax.set_xticks(range(len(tokens)))
            ax.set_yticks(range(len(tokens)))
            ax.set_xticklabels(labels, rotation=90, fontsize=5)
            ax.set_yticklabels(labels, fontsize=5)
            summary = probe.head_summary(w[None])
            ax.set_title(
                f"L{layer}H{head}  H={summary['entropy']:.2f}  "
                f"self={summary['self_weight']:.2f}",
                fontsize=7,
            )
            rows.append({"layer": layer, "head": head, **summary})
    fig.suptitle("Causal attention on 'The Time Traveller ' (row = query, column = key)", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return rows


def main() -> int:
    results = ROOT / "results"
    models_dir = ROOT / "models"
    text = (ROOT / "data" / "corpus.txt").read_text()
    vocab = data.load_vocab(models_dir / "vocab.json")
    ids = vocab.encode(text)
    splits = data.split_ids(ids)
    summary = read_summary(results / "lm_summary.csv")
    chosen = best_per_config(summary)
    print("best checkpoint per width:")
    for row in chosen:
        print(f"  {row['stem']}: val {float(row['val_bpc']):.3f} test {float(row['test_bpc']):.3f}")

    runs = []
    for row in chosen:
        model, meta = load_run(models_dir / row["stem"])
        block = int(meta["config"]["block"])
        val_w = data.build_windows(splits["val"], block=block, stride=block // 2)
        test_w = data.build_windows(splits["test"], block=block, stride=block // 2)
        val = evaluate_lm(model, val_w)
        test = evaluate_lm(model, test_w)
        runs.append(
            {
                **{k: row[k] for k in ("stem", "config", "d_model", "n_layers", "n_heads", "block", "params")},
                "val": val,
                "test": test,
            }
        )
        print(f"  {row['stem']}: test {test['bpc']:.3f} bpc")

    # N-gram floor on the same split.
    baselines = all_baselines(splits["train"], splits["test"], vocab.size)
    with (results / "baselines.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "order", "loss", "ppl", "bpc", "tokens"])
        writer.writeheader()
        for row in baselines:
            writer.writerow({k: row[k] for k in writer.fieldnames})

    # Position ablation on the main width.
    main_model, main_meta = load_run(models_dir / chosen[-1]["stem"])
    main_block = int(main_meta["config"]["block"])
    main_test = data.build_windows(splits["test"], block=main_block, stride=main_block // 2)
    pos = probe.positional_ablation(main_model, main_test, evaluate_lm)
    with (results / "positional.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "test_bpc", "test_acc"])
        writer.writerow(["with learned positions", pos["with_positions"]["bpc"], pos["with_positions"]["acc"]])
        writer.writerow(["positions switched off", pos["without_positions"]["bpc"], pos["without_positions"]["acc"]])

    # Permutation check on a fresh bidirectional encoder (structural property).
    from attn_lab.model import AttentionTagger

    probe_model = AttentionTagger(vocab=8, d_model=32, n_heads=2, block=16, causal=False, seed=0)
    perm = probe.permutation_check(probe_model, np.arange(16, dtype=np.int32)[None, :] % 8, seed=1)

    # Attention maps and per-head statistics.
    head_rows = plot_attention(main_model, vocab, "The Time Traveller ", results / "attention_maps.png")
    with (results / "attention_heads.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(head_rows[0].keys()))
        writer.writeheader()
        writer.writerows(head_rows)

    # Samples.
    samples = []
    for prompt in PROMPTS[:2]:
        for temperature in TEMPERATURES:
            for top_k in TOP_KS:
                out = generate(
                    main_model,
                    vocab,
                    prompt=prompt,
                    n_tokens=90,
                    temperature=temperature,
                    top_k=top_k,
                    seed=11,
                )
                samples.append(
                    {
                        "prompt": prompt,
                        "temperature": temperature,
                        "top_k": top_k,
                        "text": out,
                        **summarise_sample(out, text[: len(splits["train"])]),
                    }
                )
    lines = ["# Generation samples", "", "Fixed seed 11, 90 characters after the prompt.", ""]
    for s in samples:
        lines += [
            f"## temperature {s['temperature']}, top_k {s['top_k']}",
            "",
            "```text",
            s["text"],
            "```",
            f"distinct-2 {s['distinct_2']:.3f} · longest repeat {s['longest_repeat']} · "
            f"8-word copy rate {s['copy_rate_8word']:.3f}",
            "",
        ]
    (results / "generation_samples.md").write_text("\n".join(lines))

    # Day 16 comparison, if the sibling directory is present.
    day16 = ROOT.parent / "Day_16" / "results" / "lm_metrics.json"
    comparison = []
    if day16.exists():
        payload = json.loads(day16.read_text())
        for run in payload["runs"]:
            comparison.append(
                {
                    "model": f"{run['arch'].upper()} h={run['hidden']}",
                    "params": run["params"],
                    "val_bpc": run["val_bpc"],
                    "test_bpc": run["test_bpc"],
                }
            )
    for run in runs:
        comparison.append(
            {
                "model": f"Transformer d={run['d_model']} L={run['n_layers']} H={run['n_heads']}",
                "params": int(run["params"]),
                "val_bpc": run["val"]["bpc"],
                "test_bpc": run["test"]["bpc"],
            }
        )
    if comparison:
        lines = ["# Recurrence vs attention, same corpus and split", "",
                 "| model | params | val bpc | test bpc |", "|---|---|---|---|"]
        for row in comparison:
            lines.append(f"| {row['model']} | {row['params']:,} | {row['val_bpc']:.3f} | {row['test_bpc']:.3f} |")
        (results / "vs_day16.md").write_text("\n".join(lines) + "\n")

    payload = {
        "corpus_chars": len(text),
        "vocab": vocab.size,
        "splits": {k: int(len(v)) for k, v in splits.items()},
        "runs": runs,
        "baselines": baselines,
        "positional_ablation": pos,
        "permutation_check": perm,
        "attention_heads": head_rows,
        "samples": samples,
    }
    (results / "lm_metrics.json").write_text(json.dumps(payload, indent=2) + "\n")

    lines = ["# Transformer results", "",
             "| checkpoint | params | val bpc | test bpc | test acc |",
             "|---|---|---|---|---|"]
    for run in runs:
        lines.append(
            f"| `{run['stem']}` | {int(run['params']):,} | {run['val']['bpc']:.3f} | "
            f"{run['test']['bpc']:.3f} | {run['test']['acc']:.3f} |"
        )
    lines += ["", "N-gram floor:", "", "| model | test bpc | perplexity |", "|---|---|---|"]
    for row in baselines:
        lines.append(f"| {row['model']} | {row['bpc']:.3f} | {row['ppl']:.2f} |")
    lines += [
        "",
        f"Position ablation (test): with positions {pos['with_positions']['bpc']:.3f} bpc, "
        f"without {pos['without_positions']['bpc']:.3f} bpc.",
        "",
        f"Permutation check: max |f(perm x) - perm f(x)| = "
        f"{perm['max_abs_diff_without_positions']:.2e} without positions, "
        f"{perm['max_abs_diff_with_positions']:.2e} with them.",
    ]
    (results / "lm_summary.md").write_text("\n".join(lines) + "\n")
    print(f"\nwrote {results/'lm_metrics.json'}, attention_maps.png, generation_samples.md, vs_day16.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
