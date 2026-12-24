"""Task B: draw the block, label the operations, save a figure.

    python scripts/make_diagram.py   ->  results/architecture.png (+ .svg)

Left: the decoder-only block actually trained here. Right: the encoder-decoder
pattern, drawn because the shapes in ``docs/shapes.md`` include cross-attention
and a diagram that disagrees with the code is worse than no diagram.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

RESULTS = ROOT / "results"


def box(ax, x, y, w, h, text, fc="#eef3fb", ec="#3b5b92", fs=8.5, bold=False):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.06",
        linewidth=1.0,
        facecolor=fc,
        edgecolor=ec,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")
    return patch


def arrow(ax, x1, y1, x2, y2, color="#333333", style="-|>", lw=1.0, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle=style,
            mutation_scale=9,
            linewidth=lw,
            color=color,
            linestyle=ls,
            shrinkA=0,
            shrinkB=0,
        )
    )


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12.2, 6.8), dpi=160)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    # ---------------- left: decoder-only block ----------------
    ax.text(3.0, 6.55, "Decoder-only Transformer (the model trained here)", ha="center", fontsize=10.5, fontweight="bold")
    x = 3.0
    box(ax, x, 6.05, 3.2, 0.42, "token ids  (B, T)")
    box(ax, x, 5.5, 3.6, 0.42, "token embedding + learned positions  (B, T, d)")
    arrow(ax, x, 5.84, x, 5.71)

    # block container
    ax.add_patch(
        FancyBboxPatch(
            (0.55, 2.02), 4.9, 3.0, boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.1, linestyle="--", facecolor="#fbfbf6", edgecolor="#8a8a70",
        )
    )
    ax.text(
        5.35, 4.98, "x N blocks  (N = 2 here)", fontsize=8, color="#6b6b55", ha="right",
        bbox=dict(boxstyle="round,pad=0.12", facecolor="#fbfbf6", edgecolor="none"),
    )
    box(ax, x, 4.55, 2.2, 0.36, "LayerNorm 1")
    box(ax, x, 3.95, 3.5, 0.44, "Multi-Head Self-Attention\ncausal mask: k <= q", fc="#fde9d9", ec="#b5651d")
    box(ax, x, 3.35, 2.2, 0.36, "Add  (residual)", fc="#e8f4e8", ec="#3d7a3d")
    box(ax, x, 2.85, 2.2, 0.36, "LayerNorm 2")
    box(ax, x, 2.30, 3.5, 0.44, "Feed-Forward  d -> 4d -> d\nGELU, position-wise", fc="#fde9d9", ec="#b5651d")
    arrow(ax, x, 5.29, x, 4.73)
    arrow(ax, x, 4.37, x, 4.17)
    arrow(ax, x, 3.73, x, 3.53)
    arrow(ax, x, 3.17, x, 3.03)
    arrow(ax, x, 2.67, x, 2.52)
    arrow(ax, x, 2.08, x, 1.77)
    # residual stream: bypass the attention and FF branches
    arrow(ax, 1.05, 5.05, 1.05, 3.35, color="#3d7a3d", ls="--", lw=0.9)
    arrow(ax, 1.05, 3.35, 1.90, 3.35, color="#3d7a3d", ls="--", lw=0.9)
    arrow(ax, 1.05, 3.17, 1.05, 2.02, color="#3d7a3d", ls="--", lw=0.9)
    ax.text(0.82, 3.85, "residual stream", rotation=90, fontsize=6.8, color="#3d7a3d", ha="center")

    box(ax, x, 1.58, 2.4, 0.38, "Final LayerNorm")
    box(ax, x, 1.05, 3.4, 0.38, "Linear  d -> vocab  (64 logits)")
    box(ax, x, 0.55, 3.0, 0.38, "softmax -> next-character probabilities")
    arrow(ax, x, 1.39, x, 1.24)
    arrow(ax, x, 0.86, x, 0.74)

    # ---------------- right: encoder-decoder ----------------
    ax.text(9.2, 6.55, "Encoder-decoder pattern (cross-attention shapes)", ha="center", fontsize=10.5, fontweight="bold")
    ex, dx = 7.55, 10.55
    box(ax, ex, 6.0, 2.0, 0.36, "source tokens")
    box(ax, ex, 5.45, 2.4, 0.4, "embedding + positions")
    box(ax, ex, 4.75, 2.6, 0.52, "N x [self-attention\nbidirectional + FFN]", fc="#e3f0fb", ec="#2f6ea5")
    box(ax, ex, 4.05, 2.0, 0.36, "encoder memory\n(B, Tk, d)", fc="#dcebdc", ec="#3d7a3d")
    arrow(ax, ex, 5.82, ex, 5.65)
    arrow(ax, ex, 5.25, ex, 5.01)
    arrow(ax, ex, 4.49, ex, 4.23)

    box(ax, dx, 6.0, 2.0, 0.36, "target tokens (shifted)")
    box(ax, dx, 5.45, 2.4, 0.4, "embedding + positions")
    box(ax, dx, 4.75, 2.7, 0.52, "N x [masked self-attention\n+ cross-attention + FFN]", fc="#fde9d9", ec="#b5651d")
    box(ax, dx, 4.05, 2.2, 0.36, "Linear -> target vocab")
    arrow(ax, dx, 5.82, dx, 5.65)
    arrow(ax, dx, 5.25, dx, 5.01)
    arrow(ax, dx, 4.49, dx, 4.23)

    # cross-attention arrow from memory to decoder block
    arrow(ax, ex + 1.0, 4.05, dx - 1.35, 4.75, color="#3d7a3d", lw=1.3)
    ax.text(
        8.95, 4.35, "K, V from encoder\nQ from decoder", fontsize=6.8, color="#3d7a3d",
        ha="center", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.9),
    )

    # annotation
    ax.text(
        9.3, 1.35,
        "Pre-LN: normalise, then attend, then add.\n"
        "The residual stream is never normalised in place,\n"
        "so gradients reach the embedding through a sum of identities.",
        fontsize=7.6, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f7f7f2", edgecolor="#cccccc"),
    )
    ax.text(
        3.0, 0.12,
        "scores = QK^T / sqrt(d_head) + mask;  A = softmax(scores);  out = A V",
        fontsize=7.4, ha="center", color="#444444",
    )

    fig.tight_layout()
    for suffix in ("png", "svg"):
        fig.savefig(RESULTS / f"architecture.{suffix}", bbox_inches="tight")
    plt.close(fig)
    print("wrote results/architecture.png and results/architecture.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
