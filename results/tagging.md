# Causal vs bidirectional attention

Last-occurrence labelling: 24 symbols from an 8-symbol alphabet, label 1
when the symbol never appears again later in the window. Positives are
31.9% of positions; majority-class accuracy is 0.681.

| model | params | offline acc | offline recall | streaming acc | streaming recall |
|---|---|---|---|---|---|
| bidirectional (mean of 2) | 13,858 | 0.971 | 0.922 | 0.730 | 0.402 |
| causal (mean of 2) | 13,858 | 0.796 | 0.597 | 0.796 | 0.597 |

Streaming keeps the trained weights and replaces the mask with a prefix
mask. Because the model is one block deep, that is exactly the per-position
causal computation, not an approximation.

The causal model's offline and streaming rows are identical by construction;
it never had access to the future to lose.

![masks](../results/attention_masks.png)
