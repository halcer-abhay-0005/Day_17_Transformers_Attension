# Recurrence vs attention: the trade-off, without a winner

Task D asks for a comparison in terms of context, compute and sequence length.
The honest answer is a table of regimes, not a verdict.

## The two cost models

For sequence length `T`, model width `d`:

| | recurrence (LSTM/GRU) | self-attention |
|---|---|---|
| arithmetic per layer | `O(T d^2)` | `O(T^2 d)` for scores + `O(T d^2)` for projections |
| memory for activations | `O(T d)` | `O(T^2)` per head for the score matrix |
| parallelism over time | none, step `t` needs `t-1` | full, all positions at once |
| state at inference | `O(d)` regardless of prefix | KV cache `O(T d)`, grows with prefix |
| path between positions `i` and `j` | `O(|i-j|)` matrix products | one attention hop |
| inductive bias | locality, order, recency | none beyond what is injected |

The asymptotic line "attention is quadratic, recurrence is linear" is true and
incomplete. The quadratic term is in `T`; the linear term is in `T` with a
`d^2` constant. At the lengths measured here, the recurrence is faster from
`T=64` upward (`results/cost_scaling.md`), but the slope is the part that
generalises: the fitted log-log slopes were 1.78 for attention and 1.00 for
recurrence. At `T=1024` the attention layer took 56.6 ms against 4.2 ms for the
recurrence. On a GPU the constants change; the slope does not.

## Context

A recurrent model carries a fixed-size state. In principle it can represent
arbitrary history; in practice the state is a bottleneck, and Day 16's gate
ablations show the model relying on a few dimensions. Attention has direct
access to every visible token, so a dependency 20 tokens back is one hop, not 20.

The cost is that attention has no built-in notion of distance or order. Position
must be injected, and the model must learn that nearby tokens matter more if
that is true. A recurrent model gets that prior for free.

## Data efficiency

This is where the small-data result matters. On 24k characters:

<!-- TRADEOFF_TABLE -->

The 110k-parameter Transformer roughly ties the 29k-parameter GRU; the 31k
Transformer is worse. Attention is not a free upgrade on a small corpus. The
likely reasons are the lack of an order prior, the larger parameter count, and
the fact that a recurrent net shares weights across every timestep, which is a
strong regulariser. Dropout closed most of the gap; without it the Transformer
overfit after about 15 epochs and never recovered.

## Streaming

A recurrent model updates a fixed-size state per token: constant memory, constant
compute, no re-reading. Attention needs a KV cache that grows with the prefix,
and generating token `t` costs `O(t)` attention work. For long streams, that is
the difference between a phone and a data centre.

This is why "attention replaced recurrence" is a statement about training
parallelism and quality at scale, not about every deployment constraint.

## The table I would actually use

| constraint | better fit |
|---|---|
| tiny dataset, strong order prior | GRU/LSTM |
| long sequences, limited memory | recurrence, or a sparse/linear attention variant |
| training on many GPUs, long-range dependencies | attention |
| streaming with constant memory | recurrence |
| fixed document, need global context | bidirectional attention |
| generation with a growing prefix | causal attention + KV cache |

The two are not mutually exclusive. Hybrid stacks (a recurrent encoder, an
attention decoder) are a legitimate answer, and the "which is better" question
usually hides a constraint that decides it.
