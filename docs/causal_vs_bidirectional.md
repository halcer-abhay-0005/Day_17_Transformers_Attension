# Causal vs bidirectional attention, and what streaming costs

## Two masks, two contracts

A **causal** mask lets position `t` see keys `0..t`. A **bidirectional** encoder
has no mask, so every position sees every other position. The block is the same;
only the additive mask changes.

The mask is a promise about what information will exist when the output is used:

* causal: "I will only ever need the past" — valid for generation and streaming;
* bidirectional: "the whole input is available before I answer" — valid for a
  stored document, a search query, a classification request;
* bidirectional at training time, causal at serving time: a bug waiting to
  happen, because the model learned to use information that will not be there.

## The experiment

The task is the one Day 16 used: 24 symbols from an 8-symbol alphabet, label 1
when a symbol never appears again later in the window. The label is defined by
the future. Positives are about a third of positions, so majority-class accuracy
is about 0.68 and accuracy alone flatters a model that never predicts 1.

Three evaluations:

1. **Offline, bidirectional.** No mask. The model can see the whole window.
2. **Streaming, bidirectional.** Same weights, prefix mask. This is what the
   model would have to do if the label were needed before the window ended.
3. **Causal.** Trained with the causal mask from the start.

Because the model is one block deep, the prefix mask computes exactly the
per-position streaming representation. There is no approximation and no
retraining. For a deeper model, layer 2 would see layer-1 outputs that had used
the future, and the emulation would be optimistic; the limitation is recorded.

| model | params | offline acc | offline recall | streaming acc | streaming recall |
|---|---|---|---|---|---|
| bidirectional (mean of 2 seeds) | 13,858 | **0.971** | **0.922** | 0.730 | 0.402 |
| causal (mean of 2 seeds) | 13,858 | 0.796 | 0.597 | **0.796** | **0.597** |

Seed 0 of the bidirectional model is 0.948 / 0.859 offline and 0.742 / 0.561
streaming; seed 1 is 0.995 / 0.985 and 0.717 / 0.243. The streaming recall is
noisy because the failure depends on where in the window the label falls, but
the two seeds lose 0.21-0.28 accuracy and 0.30-0.74 recall. The causal seeds are
0.797 / 0.577 and 0.794 / 0.618, identical offline and streaming.

## Reading the result

The bidirectional model is close to ceiling offline and loses a large part of
its positive recall when the future is removed. The causal model is weaker
offline but its streaming number is identical to its offline number, because it
never had anything to lose.

That gap is the price of training on future information. It is not a
regularisation trick and it cannot be fixed by fine-tuning on prefixes: the
model has learned a function whose inputs do not exist at serving time.

## The leak, measured twice

The textbook demonstration is: remove the causal mask, train on next-token
targets, and watch the loss collapse because token `t+1` is visible at position
`t`. I ran it. It did not collapse.

| probe | mask at evaluation | test bpc |
|---|---|---|
| same-position target (`y = x`) | none | **0.024** |
| same-position target | causal | 0.014 |
| next-token target (`y = x[t+1]`) | none | 4.182 |
| next-token target | causal | 3.335 |

The same-position target collapses immediately: the answer is at the token's own
position and self-attention can read it. A causal mask does not help, because
masking hides the future, not the present.

The next-token target did **not** collapse in twelve epochs. The answer is
visible at `t+1`, but exploiting it requires query `t` to match key `t+1` for
every `t` — a position shift in absolute position space. The model learned some
language and plateaued at 4.18 bpc, worse than the causal model's 2.905.

Day 16's BiLSTM version did collapse to 0.153 bpc. The difference is
architectural: a backward LSTM at position `t` starts at `t+1`, so the shift is
free. A Transformer has to learn it. The structural risk is real, the collapse
is objective- and optimisation-dependent, and "remove the mask and the loss is
zero" is a hypothesis until it is run. The full record is in
`results/leakage.md`.

## When bidirectional is the right choice

* tagging or classifying a document that is already complete;
* retrieval and embedding models, where the query and document are both fixed;
* masked language modelling, where the corruption is the point;
* any encoder in an encoder-decoder system, because the source is complete
  before decoding starts.

## When it is not

* live transcription, live translation, autocomplete, chat;
* any feature computed per event as events arrive;
* any system whose training window and serving window differ.

The fix is not "use a prefix mask on the bidirectional model". That is a
deployment patch that throws away the thing the model was trained to do. The fix
is to train with the mask that will be available at serving time, and to measure
the streaming number before shipping.
