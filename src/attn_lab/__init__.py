"""Day 17 — attention and Transformer internals, written by hand in NumPy.

The package is split along the same lines as the maths:

* :mod:`attn_lab.attention` — scaled dot-product attention, masks, multi-head
  projections, forward and backward;
* :mod:`attn_lab.block` — feed-forward, pre-LN residual block, encoder stack;
* :mod:`attn_lab.model` — a character-level decoder-only Transformer and a
  one-block tagging encoder, both with hand-derived gradients;
* :mod:`attn_lab.data`, :mod:`attn_lab.train` — the same windowing and training
  plumbing as Day 16, so the numbers are comparable;
* :mod:`attn_lab.api` — FastAPI track, part 3 of 16 (request bodies).

No deep-learning framework is imported anywhere under ``src/``. That is the
point: Day 16 ended with a note saying the next step was to port the tagging
task to attention. This is that step, and the shapes had to be visible.
"""

__all__ = ["attention", "block", "model", "data", "train", "metrics", "sampling"]
__version__ = "0.1.0"
