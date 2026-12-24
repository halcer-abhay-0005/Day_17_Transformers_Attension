# Daily report — Day 17
- **Developer:** Abhay Gour
- **Assignment:** Day 17 - Transformers Attension
- **Date:** 2026-12-24
- **Repository URL:** https://github.com/halcer-abhay-0005/Day_17_Transformers_Attension.git
- **Latest commit hash:** `33888b5`
- **Pull Request:** N/A — no pull request created

## Topics learned

Scaled dot-product attention and why the `sqrt(d_k)` is there; queries, keys and
values as three learned projections rather than a lookup; multi-head splitting
and merging; causal, prefix and padding masks; pre-LN residual blocks;
position-wise feed-forward layers; learned position embeddings and exact
permutation equivariance; the encoder-only / decoder-only / encoder-decoder
split; cross-attention shapes; the quadratic cost of the score matrix. FastAPI
request bodies: `BaseModel`, `Field` constraints, `field_validator`,
`extra="forbid"`, `response_model`, and the difference between an input and an
output schema.

## What I can explain without notes

* Why attention scores are divided by `sqrt(d_head)`: the dot product of two
  unit-variance vectors over `d_head` dimensions has variance `d_head`, and an
  unscaled softmax is nearly one-hot with a vanishing Jacobian.
* Why the residual is added to the un-normalised stream in a pre-LN block, and
  what changes if the norm moves outside the residual.
* Why `f(Px) = P f(x)` for attention without positions, to float round-off, and
  why a causal mask only partly breaks that symmetry.
* Why the causal mask makes next-token training honest even though a
  bidirectional model does not automatically learn to cheat: the target is
  visible, but exploiting it requires a position-shift pattern.
* Why the cross-attention score matrix is `(Tq, Tk)` and why a `(Tq, Tq)` mask
  can broadcast silently when the lengths match.
* Why `TicketOut` is a separate model: the stored record has fields the client
  must not see, and `response_model` makes the omission structural.

## Implementation completed

* `src/attn_lab/nn.py` — stable softmax with a zeroed fully-masked row, layer
  norm forward/backward, GELU-tanh forward/backward, masked cross-entropy,
  AdamW, global-norm clipping, warmup-cosine schedule.
* `src/attn_lab/attention.py` — scaled dot-product attention, causal/prefix/
  padding masks, split/merge heads, multi-head self- and cross-attention with
  hand-derived backward passes, attention entropy.
* `src/attn_lab/block.py` — feed-forward, pre-LN encoder block, decoder block
  with cross-attention, encoder stack, all with backward passes.
* `src/attn_lab/model.py` — `CharTransformer` (decoder-only LM) and
  `AttentionTagger` (one block, causal or bidirectional), both with gradients.
* `src/attn_lab/train.py`, `tagger.py` — training loops, early stopping with
  weight restore, evaluation, checkpoint save/load.
* `src/attn_lab/api.py` — eight endpoints, including the part-3 ticket body
  exercise and a `POST /attention` endpoint that returns a real head's matrix.
* Ten scripts: corpus prep, LM training, leakage probes, evaluation, shape
  walkthrough, cost benchmark, tagger study, diagram, pretrained inspection,
  server + smoke client.
* 6 LM checkpoints (2 widths × 3 seeds), 2 leak-probe checkpoints, 4 tagger
  checkpoints, 6 figures, 20+ CSV/markdown result files, one API smoke log.

## Tests and experiment results

`pytest`: **45 passed** in 0.3 s. Includes finite-difference gradient checks for
multi-head attention, cross-attention, the decoder block, and the whole LM;
causal-isolation tests (changing the last token must not change earlier logits);
permutation tests; window-alignment tests; the tagger control (causal offline ==
streaming exactly); and API tests that assert the `loc` and `type` of every 422.

Headline numbers:

| model | params | val bpc | test bpc |
|---|---|---|---|
| 4-gram baseline | — | — | 3.405 |
| GRU h=64 (Day 16) | 28,928 | 2.736 / 2.762 / 2.728 | 2.932 / 2.913 / 2.904 |
| Transformer d=64 | 110,400 | 2.743 / 2.775 / 2.768 | 2.905 / 2.947 / 2.905 |
| Transformer d=32 | 30,656 | 2.921 / 2.957 / 2.878 | 3.058 / 3.127 / 3.023 |

Position ablation: 2.905 → 3.816 bpc with the table zeroed. Permutation check:
1.33e-15 without positions, 2.74 with them.

Causal vs bidirectional tagging (mean of 2 seeds): bidirectional 0.971 accuracy
/ 0.922 recall offline, 0.730 / 0.402 streaming; causal 0.796 / 0.597 both.

Leak probes: same-position target 0.024 bpc; next-token target 4.182 bpc
bidirectional, 3.335 with a causal mask.

Cost: attention slope 1.78, recurrence 1.00; at T=1024, 56.6 ms vs 4.15 ms for
one layer, 67 MB of scores in float64.

Pretrained: SmolLM-135M, 134.5M parameters, 30 layers, 9 heads, 3 KV heads,
2,048 positions, 49,152-token BPE. Prompt of 40 characters is 10 tokens; top
next token ` He` at 0.412.

## One bug and its root cause

The API crashed on import with `KeyError: 'val_bpc'`. `pick_best_checkpoint`
read `results/lm_runs.csv`, which is the per-epoch training log, and looked for a
column that only exists in `results/lm_summary.csv`, the one-row-per-checkpoint
file. The two files are produced by the same script and have similar names, and
I wrote the API against the wrong one.

Root cause: I conflated "the file with the runs" with "the file with one row per
run". The per-epoch log has `val_loss`, not `val_bpc`, and it has 300 rows, not
one per checkpoint. The fix was to read the summary and to guard on the column
being present, with a fixed fallback. The test suite would not have caught this
on a clean checkout because the test app is built with an explicit checkpoint;
it only appeared when the module-level `create_app()` ran. That is worth
remembering: import-time side effects need at least one import in the tests.

A second, smaller one: the training-curve plot raised
`ValueError: setting an array element with a sequence` because seeds stopped at
different epochs and `np.array(list_of_lists)` got a ragged list. Root cause:
early stopping makes the runs different lengths, and the plotting code assumed a
rectangular array. Fixed by building an epoch × seed matrix padded with NaN and
using `nanmean`/`nanmin`/`nanmax`.

## One design decision and why

Two heads, dropout 0.1, block 32, chosen on validation after the first
configuration overfit. Four heads at block 64 with no dropout reached 3.64 bpc
on validation and got worse after epoch 15; two heads at block 32 with dropout
reached 2.74. I kept the smaller, regularised model even though it is further
from the "standard" 4-head, 4x-width recipe, because on 24k characters the
standard recipe lost to a simpler one at every epoch, not just at the end.

The cost is that the comparison with Day 16's GRU is no longer a clean
architecture experiment: the Transformer needed dropout, the GRU did not, and
the d=64 model has 3.8x the parameters. The d=32 row is the closer comparison,
and it loses. I would rather report that than tune the Transformer until it
wins and call the result an architectural fact.

## Blocker and what I tried

GPT-2 generated degenerate repetitions ("The Time Traveller  (1948)" four times,
then a loop) while its loss on coherent text was normal. I checked the obvious
causes in order: reloaded with `attn_implementation="eager"` to rule out the
attention backend; wrote a NumPy forward pass directly from the safetensors
weights and got the same logits, which ruled out a framework bug and a shape
bug; tried `distilgpt2` and got the same looping; tried SmolLM-135M and got
coherent text. The checkpoint's weights have unusually large layer-norm gains
(max 17.4) and embedding std 0.144, so the most likely explanation is that the
`gpt2` artefact served in this environment is not the original. I did not spend
more time on it: the task asks for a suitable pretrained model, SmolLM-135M is
one, and the GPT-2 configuration is recorded in `docs/model_card.md` with a note
that its generations were not used. The NumPy forward pass that ruled out my own
code is described in `docs/model_card.md`; it is the most useful thing to come
out of the detour.

## Tomorrow's plan

* Run the tagging task with a two-block model and compare the prefix-mask
  streaming emulation against true per-prefix inference. The one-block result is
  exact; the two-block one will quantify how optimistic the emulation is.
* Add weight tying between the embedding and the readout, and see whether it
  helps the d=32 model, where the 4k-parameter saving is a larger fraction.
* Replace learned positions with RoPE on the same corpus; the permutation
  experiment gives a clean before/after.
* Add a KV cache to `/generate`; the current API recomputes the 32-character
  window for every token, which is fine now and wrong at any real length.
* Probe for induction heads (previous-token + match) in layer 1; the current
  head statistics are descriptive, not mechanistic.
