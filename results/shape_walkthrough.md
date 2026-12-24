# Shape walkthrough

Batch B=8, sequence T=32, d_model=64, heads=2, d_head=32, d_ff=256, vocab=64.

| tensor | shape | operation |
|---|---|---|
| `token ids` | `(8, 32)` | int32 |
| `E[ids]` | `(8, 32, 64)` | embedding lookup |
| `P[:T]` | `(32, 64)` | learned position table |
| `x0` | `(8, 32, 64)` | E[ids] + P[:T] |
| `LN1(x)` | `(8, 32, 64)` | normalise last axis |
| `Q, K, V` | `(8, 32, 64)` | three projections |
| `per-head Q` | `(8, 2, 32, 32)` | split_heads |
| `scores` | `(8, 2, 32, 32)` | Q K^T / sqrt(d_head) |
| `attention weights` | `(8, 2, 32, 32)` | softmax over keys, causal mask |
| `per-head context` | `(8, 2, 32, 32)` | weights V |
| `merged context` | `(8, 32, 64)` | merge_heads |
| `attention output` | `(8, 32, 64)` | context W_o + b_o |
| `x1 = x0 + h` | `(8, 32, 64)` | residual |
| `LN2(x1)` | `(8, 32, 64)` |  |
| `FF hidden` | `(8, 32, 256)` | GELU(W1 x + b1) |
| `FF output` | `(8, 32, 64)` | W2 a + b2 |
| `block output` | `(8, 32, 64)` | x1 + FF(LN2(x1)) |
| `final LN` | `(8, 32, 64)` | after 2 blocks |
| `logits` | `(8, 32, 64)` | W_out h + b_out; 64 = vocabulary |

Checks that are easy to get wrong, and the assertion that catches them:

* `scores.shape == (B, H, T, T)` — got `(8, 2, 32, 32)`.
* `weights.sum(-1)` is 1.0 on every unmasked row — max deviation `2.22e-16`.
* `logits.shape == (B, T, vocab)` — got `(8, 32, 64)`.

## Parameter budget

| component | parameters |
|---|---|
| token embedding E | 4,096 |
| position embedding P | 2,048 |
| one Transformer block | 49,984 |
| 2 blocks | 99,968 |
| final layer norm | 128 |
| readout W_out + b_out | 4,160 |
| **total** | **110,400** |

Inside one block: attention is `4*d^2 + 4*d` = 16,640, feed-forward is `2*d*d_ff + d_ff + d` = 33,088, and the two layer norms are 256. The feed-forward is the larger half, which surprises most people the first time they add it up.

## Encoder-decoder shapes (cross-attention)

Decoder query length Tq=5, encoder memory length Tk=9:

* self-attention scores: `(2, 2, 5, 5)`
* cross-attention scores: `(2, 2, 5, 9)` (queries from the decoder, keys/values from the encoder)
* decoder output: `(2, 5, 64)`

The cross-attention mask is `(Tq, Tk)`, not `(Tq, Tq)`. That shape mismatch
is the usual first error when adding an encoder-decoder model.
