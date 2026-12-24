# Transformer results

| checkpoint | params | val bpc | test bpc | test acc |
|---|---|---|---|---|
| `lm_transformer_d32_L2_seed2` | 30,656 | 2.878 | 3.023 | 0.390 |
| `lm_transformer_d64_L2_seed0` | 110,400 | 2.743 | 2.905 | 0.423 |

N-gram floor:

| model | test bpc | perplexity |
|---|---|---|
| 1-gram | 4.448 | 21.82 |
| 2-gram | 4.000 | 16.00 |
| 3-gram | 3.566 | 11.85 |
| 4-gram | 3.405 | 10.60 |

Position ablation (test): with positions 2.905 bpc, without 3.816 bpc.

Permutation check: max |f(perm x) - perm f(x)| = 1.33e-15 without positions, 2.74e+00 with them.
