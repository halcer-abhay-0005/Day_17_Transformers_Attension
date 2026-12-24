# Shapes and parameter counts

The generated version, with the exact numbers printed by the code, is
`results/shape_walkthrough.md`. This page is the reference table.

## Notation

| symbol | meaning | value in the main model |
|---|---|---|
| `B` | batch size | 32 |
| `T` | sequence length / context | 32 |
| `V` | vocabulary size | 64 |
| `d` | model width | 64 |
| `H` | attention heads | 2 |
| `d_head` | width per head | 32 |
| `d_ff` | feed-forward width | 256 (4d) |
| `N` | blocks | 2 |

## Forward pass

| tensor | shape | note |
|---|---|---|
| `ids` | `(B, T)` | int32 token ids |
| `E[ids]` | `(B, T, d)` | token embedding lookup |
| `P[:T]` | `(T, d)` | learned position table |
| `x0` | `(B, T, d)` | `E[ids] + P[:T]`, then dropout |
| `LN1(x)` | `(B, T, d)` | normalise last axis |
| `Q, K, V` | `(B, T, d)` | three projections |
| `Q_h, K_h, V_h` | `(B, H, T, d_head)` | `split_heads` |
| `scores` | `(B, H, T, T)` | `Q_h K_h^T / sqrt(d_head) + mask` |
| `A` | `(B, H, T, T)` | softmax over the last axis |
| `context_h` | `(B, H, T, d_head)` | `A V_h` |
| `context` | `(B, T, d)` | `merge_heads`, then `W_o` |
| `x1` | `(B, T, d)` | residual: `x0 + attention` |
| `LN2(x1)` | `(B, T, d)` | |
| `FF hidden` | `(B, T, d_ff)` | `GELU(W1 x + b1)` |
| `FF out` | `(B, T, d)` | `W2 a + b2` |
| `y` | `(B, T, d)` | `x1 + FF out` |
| `final LN` | `(B, T, d)` | after N blocks |
| `logits` | `(B, T, V)` | `W_out h + b_out` |

Two invariants worth asserting in code, and asserted in
`tests/test_attention.py`:

* every row of `A` sums to 1 over visible keys;
* `A[b, h, q, k] == 0` for `k > q` under a causal mask.

## Backward pass

The shapes mirror the forward pass. The two that are easy to get wrong:

* `dA` has the shape of `A`; the softmax backward is
  `A * (dA - sum(dA * A)) / sqrt(d_head)`, elementwise, with the sum over keys.
* `dW_q = x_flat^T @ dq_flat` where `x` is the *input to the projection*, not
  the query. This is the same outer-product rule that caught the GRU bug in
  Day 16.

## Parameter count, main model

| component | calculation | parameters |
|---|---|---|
| token embedding | `V d` | 4,096 |
| position embedding | `T d` | 2,048 |
| attention per block | `4 d^2 + 4 d` | 16,640 |
| feed-forward per block | `2 d d_ff + d_ff + d` | 33,088 |
| layer norms per block | `4 d` | 256 |
| one block | sum | 49,984 |
| two blocks | `2 x` | 99,968 |
| final layer norm | `2 d` | 128 |
| readout | `d V + V` | 4,160 |
| **total** | | **110,400** |

The d=32 model (`d_ff=128`) is 30,656 parameters, which is close to Day 16's
28,928-parameter GRU. That is the comparison used for the "matched width" row.

## Cross-attention

For a decoder with query length `Tq=5` and encoder memory length `Tk=9`:

| tensor | shape |
|---|---|
| decoder `x` | `(B, 5, d)` |
| memory | `(B, 9, d)` |
| cross-attention `Q` | `(B, 5, d)` |
| cross-attention `K, V` | `(B, 9, d)` |
| cross-attention scores | `(B, H, 5, 9)` |
| cross-attention output | `(B, 5, d)` |

The mask is `(Tq, Tk)`. A `(Tq, Tq)` causal mask happens to broadcast when
`Tq == Tk`, which is exactly when the bug is hardest to see.
