# Viva answers, without notes

## 1. What are queries, keys and values?

Three learned linear projections of a token's vector. The query is what this
position is looking for, the key is what a position advertises, and the value is
what it contributes if it is attended to. Attention compares each query with
every key by dot product, softmaxes the scores into weights, and returns the
weighted sum of the values.

In self-attention all three come from the same sequence. In cross-attention the
queries come from the decoder and the keys and values come from the encoder. The
names are a metaphor; the mechanism is a content-based weighted average, not a
symbolic lookup.

## 2. Why scale attention scores?

Because the dot product of two `d_k`-dimensional vectors with roughly unit
variance entries has variance `d_k`. Without scaling, the softmax logits grow
with width, the distribution saturates toward one-hot, and the Jacobian of the
softmax becomes tiny almost everywhere, so gradients vanish. Dividing by
`sqrt(d_k)` keeps the scores at unit scale and the softmax in a region where it
still has a useful gradient.

It also makes the comparison across head widths meaningful: a `d_head=128` head
and a `d_head=32` head otherwise start with very different score magnitudes.

## 3. What is causal masking?

An additive mask that sets the score for every future key to a large negative
number, so after softmax its weight is zero. Position `t` can attend to keys
`0..t` and nothing later.

It is what makes next-token training honest: the representation used to predict
token `t+1` never read token `t+1`. Without it, the target is visible at some
position in the input. Whether the model exploits that is a separate question:
in this repository a bidirectional run on next-token targets did not collapse
(4.18 bpc), because copying `t+1` requires a position shift, while a
same-position target collapsed to 0.024 bpc. Day 16's BiLSTM collapsed to 0.153
bpc because its backward scan makes the shift free. The mask is the contract;
the collapse is an optimisation outcome, not a law.

## 4. Why do Transformers need positional information?

Because self-attention is permutation-equivariant. It sums over a set of keys,
so permuting the input permutes the output rows and changes nothing else. "Dog
bites man" and "man bites dog" have the same multiset of tokens. Position has to
be injected, usually by adding a learned table or a sinusoid to the embeddings,
or by a relative scheme such as RoPE or ALiBi inside the attention scores.

A causal mask alone does not solve it: it tells the model how many tokens are
visible, not which content is at which distance. The permutation check in this
repository shows the exact equivariance with positions off (difference at
float round-off) and its loss with positions on.

## 5. Why can attention cost grow quickly with sequence length?

The score matrix is `B * H * Tq * Tk`. For self-attention that is `B H T^2`
numbers before any activations or gradients, and the softmax and the `A V`
product both touch all of them. Doubling the sequence length quadruples that
term.

The projections are linear in `T`, so at short lengths they dominate; at long
lengths the quadratic term does. At `T=1024`, batch 4, 2 heads, one layer, the
score matrix is 8.4 million numbers (67 MB in float64). That is why long-context
work is mostly about avoiding the full matrix: sparsity, linear attention, KV
caching for generation, or chunked attention.
