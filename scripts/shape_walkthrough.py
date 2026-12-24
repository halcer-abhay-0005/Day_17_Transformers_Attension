"""Task A: write down every shape, and trace one attention example by hand.

    python scripts/shape_walkthrough.py

The numbers in ``results/attention_example.md`` and
``results/shape_walkthrough.md`` are produced here; nothing is typed in by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from attn_lab.attention import MultiHeadAttention, causal_mask  # noqa: E402
from attn_lab.block import TransformerDecoderBlock  # noqa: E402
from attn_lab.model import CharTransformer  # noqa: E402
from attn_lab.nn import count_params, softmax  # noqa: E402

RESULTS = ROOT / "results"


def fmt(a: np.ndarray, digits: int = 3) -> str:
    return np.array2string(np.asarray(a), precision=digits, suppress_small=True)


def attention_example() -> str:
    q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    k = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    v = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    dk = q.shape[-1]
    scores = q @ k.T
    scaled = scores / np.sqrt(dk)
    weights = softmax(scaled, axis=-1)
    context = weights @ v
    rows = [
        ("Q (3 x 2)", q),
        ("K (3 x 2)", k),
        ("V (3 x 2)", v),
        ("scores = Q K^T (3 x 3)", scores),
        (f"scores / sqrt(d_k), d_k={dk} (3 x 3)", scaled),
        ("softmax rows (3 x 3)", weights),
        ("output = weights V (3 x 2)", context),
    ]
    lines = [
        "# One attention step, by hand",
        "",
        "Three tokens, `d_k = 2`. The point of the tiny width is that every number",
        "below can be checked with a calculator.",
        "",
    ]
    for title, arr in rows:
        lines += [f"## {title}", "", "```text", fmt(arr), "```", ""]
    lines += [
        "## What to notice",
        "",
        "* Row 0 of the scores is `[1, 0, 1]`: token 0 compares itself and token 2",
        "  equally, and ignores token 1.",
        "* Dividing by `sqrt(2)` keeps the softmax from saturating. Without it the",
        "  same row would be `[1, 0, 1]` before softmax, and a `d_k=64` dot product",
        "  would routinely reach ±8, where softmax is nearly one-hot.",
        "* Each row of the weight matrix sums to 1, and the output row is a convex",
        "  combination of the three value rows. Attention cannot invent a value; it",
        "  can only mix the ones present.",
        "* There is no position in this calculation. Permute the three tokens and the",
        "  output rows permute with them; that is the property the positional",
        "  encoding exists to break.",
        "",
    ]
    return "\n".join(lines)


def shape_table() -> str:
    model = CharTransformer(64, d_model=64, n_heads=2, n_layers=2, block=32, seed=0)
    b, t = 8, 32
    ids = np.zeros((b, t), dtype=np.int32)
    logits, cache = model.forward(ids)
    block_cache = cache["enc"]["blocks"][0]
    attn_cache = block_cache["c_attn"]
    d, h, dh, ff = 64, 2, 32, 256
    rows = [
        ("token ids", (b, t), "int32"),
        ("E[ids]", (b, t, d), "embedding lookup"),
        ("P[:T]", (t, d), "learned position table"),
        ("x0", (b, t, d), "E[ids] + P[:T]"),
        ("LN1(x)", (b, t, d), "normalise last axis"),
        ("Q, K, V", (b, t, d), "three projections"),
        ("per-head Q", (b, h, t, dh), "split_heads"),
        ("scores", (b, h, t, t), "Q K^T / sqrt(d_head)"),
        ("attention weights", (b, h, t, t), "softmax over keys, causal mask"),
        ("per-head context", (b, h, t, dh), "weights V"),
        ("merged context", (b, t, d), "merge_heads"),
        ("attention output", (b, t, d), "context W_o + b_o"),
        ("x1 = x0 + h", (b, t, d), "residual"),
        ("LN2(x1)", (b, t, d), ""),
        ("FF hidden", (b, t, ff), "GELU(W1 x + b1)"),
        ("FF output", (b, t, d), "W2 a + b2"),
        ("block output", (b, t, d), "x1 + FF(LN2(x1))"),
        ("final LN", (b, t, d), "after 2 blocks"),
        ("logits", (b, t, 64), "W_out h + b_out; 64 = vocabulary"),
    ]
    lines = [
        "# Shape walkthrough",
        "",
        f"Batch B={b}, sequence T={t}, d_model={d}, heads={h}, d_head={dh}, d_ff={ff}, vocab=64.",
        "",
        "| tensor | shape | operation |",
        "|---|---|---|",
    ]
    for name, shape, op in rows:
        lines.append(f"| `{name}` | `{tuple(int(s) for s in shape)}` | {op} |")
    lines += [
        "",
        "Checks that are easy to get wrong, and the assertion that catches them:",
        "",
        f"* `scores.shape == (B, H, T, T)` — got `{tuple(attn_cache['weights'].shape)}`.",
        f"* `weights.sum(-1)` is 1.0 on every unmasked row — max deviation "
        f"`{np.abs(attn_cache['weights'].sum(-1) - 1).max():.2e}`.",
        f"* `logits.shape == (B, T, vocab)` — got `{tuple(logits.shape)}`.",
        "",
        "## Parameter budget",
        "",
        "| component | parameters |",
        "|---|---|",
    ]
    per_block = sum(p.size for p in model.encoder.blocks[0].params().values())
    lines += [
        f"| token embedding E | {model.E.size:,} |",
        f"| position embedding P | {model.P.size:,} |",
        f"| one Transformer block | {per_block:,} |",
        f"| {model.n_layers} blocks | {per_block * model.n_layers:,} |",
        f"| final layer norm | {model.encoder.lnf.g.size + model.encoder.lnf.b.size:,} |",
        f"| readout W_out + b_out | {model.Wout.size + model.bout.size:,} |",
        f"| **total** | **{count_params(model.params()):,}** |",
        "",
        "Inside one block: attention is `4*d^2 + 4*d` = "
        f"{4*d*d + 4*d:,}, feed-forward is `2*d*d_ff + d_ff + d` = {2*d*ff + ff + d:,}, "
        f"and the two layer norms are {4*d:,}. The feed-forward is the larger half, "
        "which surprises most people the first time they add it up.",
        "",
        "## Encoder-decoder shapes (cross-attention)",
        "",
    ]
    decoder = TransformerDecoderBlock(64, 2, d_ff=256, seed=0)
    mem = np.zeros((2, 9, 64))
    out, dcache = decoder.forward(np.zeros((2, 5, 64)), mem, causal_mask(5))
    lines += [
        "Decoder query length Tq=5, encoder memory length Tk=9:",
        "",
        f"* self-attention scores: `{tuple(dcache['c_self']['weights'].shape)}`",
        f"* cross-attention scores: `{tuple(dcache['c_cross']['weights'].shape)}` "
        "(queries from the decoder, keys/values from the encoder)",
        f"* decoder output: `{tuple(out.shape)}`",
        "",
        "The cross-attention mask is `(Tq, Tk)`, not `(Tq, Tq)`. That shape mismatch",
        "is the usual first error when adding an encoder-decoder model.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "attention_example.md").write_text(attention_example())
    (RESULTS / "shape_walkthrough.md").write_text(shape_table())
    print((RESULTS / "attention_example.md").read_text()[:600])
    print("...")
    print("wrote results/attention_example.md and results/shape_walkthrough.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
