# Attention, from the equation to the shapes

## The problem attention was invented for

A recurrent model reads a sequence one step at a time and compresses everything
it has seen into a fixed-size hidden state. At step 200, the hidden state is the
only channel through which token 3 can influence the output, and it has been
multiplied by a matrix 197 times. Gates help (Day 16 measured that), but the
channel is still narrow and the path is still long.

Attention replaces "carry the past in a vector" with "look at the past
directly". At every position, the model computes a weighted average over all
positions it is allowed to see. The weights are computed from the content, so
the model can decide per token what is relevant instead of hoping the recurrent
state preserved it.

That is the entire motivation. Everything below is the bookkeeping.

## Queries, keys and values

Take one position's vector `x` (width `d`). Three learned linear maps produce:

```
q = x W_q + b_q      query:   what this position is looking for
k = x W_k + b_k      key:     what a position advertises to others
v = x W_v + b_v      value:   what a position actually contributes
```

In **self-attention**, all three come from the same sequence. In
**cross-attention**, queries come from the decoder and keys/values come from the
encoder: the decoder asks a question, the encoder's positions answer.

The names are a useful metaphor, not a mechanism. There is no symbolic lookup,
no discrete match, and no guarantee that a high weight means "this token caused
that output". A head can learn to attend to the previous token, to a delimiter,
to a matching bracket, or to nothing in particular, and the only way to know is
to measure it.

## Scaled dot-product attention

For a query at position `i` and keys at positions `j`:

```
score_ij = (q_i . k_j) / sqrt(d_k)
A_ij     = softmax_j(score_ij + mask_ij)
out_i    = sum_j A_ij v_j
```

In matrix form, for a batch of `B` sequences, `H` heads, query length `Tq` and
key length `Tk`:

```
Q: (B, H, Tq, d_head)
K: (B, H, Tk, d_head)
V: (B, H, Tk, d_head)
scores = Q K^T / sqrt(d_head)        (B, H, Tq, Tk)
A      = softmax(scores + mask)      (B, H, Tq, Tk)
out    = A V                         (B, H, Tq, d_head)
```

`d_head = d_model / H`. The division by `sqrt(d_head)` is not cosmetic. If the
entries of `q` and `k` are roughly independent with unit variance, their dot
product over `d_head` dimensions has variance `d_head`. At `d_head = 32`, a
typical score is around ±5.7; at `d_head = 128`, around ±11.3. Softmax with
logits of that size is nearly one-hot, and its Jacobian is nearly zero almost
everywhere. Dividing by `sqrt(d_head)` puts the scores back at unit scale, which
keeps the softmax in the region where it has a useful gradient. The paper's
footnote says exactly this; it is worth deriving once.

The mask is **additive**: `0` where a key is visible, a large negative number
where it is not. `-1e9` rather than `-inf` because a fully masked row of `-inf`
turns into NaN after the max-subtraction, and NaN travels through the residual
stream without raising anything.

## Multi-head attention

One attention head computes one weighted average. `H` heads compute `H` of them
in parallel subspaces of width `d_head`, then concatenate and project:

```
head_h = Attention(x W_q^h, x W_k^h, x W_v^h)
out    = concat(head_1, ..., head_H) W_o
```

The parameter count is the same as one `d x d` projection per matrix, because
`H * d_head = d`. What changes is the geometry: each head has its own subspace
and can specialize. In this project, two heads at `d=64` worked better than four
(see `results/vs_day16.md`); more heads is not a free improvement, especially on
24k characters.

## Causal masking

A decoder must not see the future. The mask is upper-triangular:

```
        k=0  k=1  k=2  k=3
q=0      0   -inf -inf -inf
q=1      0    0   -inf -inf
q=2      0    0    0   -inf
q=3      0    0    0    0
```

Row `q` can see keys `0..q`. This is what makes next-token training honest: the
loss at position `t` is computed from a representation that never read token
`t+1`. Without the mask the target is visible somewhere in the input, but
whether the model exploits it is an empirical question: in this repository a
bidirectional run on next-token targets did not collapse (4.18 bpc, against the
causal model's 2.905), because copying `t+1` requires a position shift. A
same-position target collapsed to 0.024 bpc, and Day 16's BiLSTM collapsed to
0.153 bpc because its backward scan makes the shift free. The mask is still the
contract; the collapse is an outcome, not a law (`results/leakage.md`).

A bidirectional encoder uses no mask at all. That is correct for tasks where the
whole input exists before the output is needed (classification, tagging a stored
document, retrieval). It is wrong for anything consumed as it arrives.

## A worked example

`results/attention_example.md` contains a three-token, `d_k=2` trace with every
intermediate matrix printed. The short version: scores are
`[[1,0,1],[0,1,-1],[1,1,0]]`, scaling by `sqrt(2)` gives
`[[0.71,0,0.71],[0,0.71,-0.71],[0.71,0.71,0]]`, softmax rows are
`[[0.40,0.20,0.40],[0.28,0.58,0.14],[0.40,0.40,0.20]]`, and the output is a
convex combination of the value rows. Every row sums to 1. Attention cannot
invent a value; it can only mix the ones present.

## What attention costs

The score matrix is `B * H * Tq * Tk`. For self-attention with `Tq = Tk = T`,
that is quadratic in `T`, and it is the memory bill before any activations. The
projection matmuls are linear in `T`; the quadratic term is the part that grows.
`results/cost_scaling.md` measures it: at `T=1024`, batch 4, 2 heads, one layer
materialises 8.4 million scores (67 MB in float64), and the fitted log-log slope
is close to 2.

## Three things attention is not

* **Not interpretable by default.** Attention weights show where a head reads,
  not why the output changed. A head can have a clean diagonal pattern and be
  functionally irrelevant.
* **Not a replacement for recurrence in every setting.** Streaming with constant
  memory is still a recurrent property. Attention needs a KV cache that grows
  with the prefix.
* **Not position-aware.** The calculation is permutation-equivariant. Position
  has to be injected, which is the next document.
