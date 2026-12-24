# Why Transformers need positional information

## Attention is permutation-equivariant

Self-attention computes, for each query position `i`:

```
out_i = sum_j softmax_j(q_i . k_j / sqrt(d)) v_j
```

The sum runs over the set of keys. If you permute the input tokens, the set is
the same, so the output rows are the same rows in the permuted order:

```
f(P x) = P f(x)
```

That is equivariance, and it is exact. It is also useless for language: "dog
bites man" and "man bites dog" have the same multiset of tokens. The model needs
a signal that says which slot each token occupies.

## The three common answers

* **Learned absolute positions.** A table `P` of shape `(T_max, d)` added to the
  token embeddings. Simple, one row per position, no extrapolation beyond
  `T_max`. This is what GPT-2 and this project use.
* **Fixed sinusoids.** `P[t, 2i] = sin(t / 10000^(2i/d))`, `P[t, 2i+1] =
  cos(...)`. No parameters, and the pattern is defined for any `t`, though
  whether the model can use unseen positions is an empirical question. The
  original Transformer used this.
* **Relative schemes.** RoPE rotates queries and keys by an angle proportional
  to position; ALiBi adds a distance penalty to the scores. Both inject position
  into the attention computation rather than the embedding, and both extrapolate
  better than a learned table. They are out of scope here, and the limitation is
  recorded.

## The measurement

Two numbers in `results/lm_metrics.json`:

1. **Permutation check.** A fresh bidirectional encoder is run on a sequence and
   on a permutation of it. With the position table switched off, the maximum
   absolute difference between `f(Px)` and `P f(x)` is **1.33e-15**, i.e. float
   round-off. With positions on, the difference is **2.74**. This is a
   structural property, not a trained behaviour, so a random model is a valid
   test subject.
2. **Position ablation.** The trained language model is evaluated with its
   position table zeroed at inference: test bits per character go from **2.905
   to 3.816**. This measures reliance, not necessity: a model trained without
   positions would learn a different function, and a causal mask alone still
   lets it count tokens to some extent.

## Why a causal mask does not remove the need for positions

The causal mask breaks full permutation symmetry, because position `t` can see
`0..t` and position `t+1` can see one more token. But it does not tell the model
*which* token is at which distance. Without a position signal, a causal model can
distinguish "first" from "later" only through the mask geometry, and two visible
tokens at different distances look identical in content. It can learn some
order-sensitive behaviour from the boundary, but it is a weak and indirect
signal. The ablation shows the trained model relies on the table heavily.

## The limitation that matters

The learned table has 32 rows. A 33-token input is not "a bit worse"; it raises
`ValueError` in `CharTransformer.forward`. There is no sliding window, no
interpolation, no RoPE. This is a 30k-character exercise, not a long-context
model, and the README says so in the limitations section.
