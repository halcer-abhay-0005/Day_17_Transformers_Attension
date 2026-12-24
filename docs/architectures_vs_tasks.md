# Match the architecture to the task

There are three shapes of Transformer, and the difference is not the block. It
is the mask and where the output is read.

| pattern | attention mask | output used | typical tasks |
|---|---|---|---|
| encoder-only | none (bidirectional) | pooled or per-position vectors | classification, tagging, retrieval, masked LM |
| decoder-only | causal | next-token distribution | generation, completion, chat, code |
| encoder-decoder | causal in decoder, none in encoder, cross-attention | next-token distribution conditioned on memory | translation, summarisation, speech-to-text, structured seq2seq |

## Encoder-only

Every position sees every other position. The representation of token `i` is
built with full knowledge of the sentence, which is exactly right when the
sentence is already complete. BERT is the canonical example; a sentence
classifier or a named-entity tagger is the canonical use.

It is the wrong choice for generation, and not because of quality: the training
objective exposes the target. If you ask a bidirectional encoder to predict token
`t+1` while token `t+1` is in its input, the model *can* copy it. Whether it does
is a separate question. In this repository, a bidirectional model on next-token
targets plateaued at 4.18 bpc (worse than the causal 2.905) because copying the
next position requires a position-shift pattern; a same-position target collapsed
to 0.024 bpc. The risk is structural, the collapse is optimisation-dependent, and
the record is in `results/leakage.md`.

## Decoder-only

The causal mask makes the model a next-token predictor at every position, so one
sequence supplies `T` training examples. GPT-2, GPT-3 and most current chat
models are this shape. The same block is used for every position; only the mask
changes.

The price is that the model cannot revise an earlier representation after seeing
a later token. That is fine for generation, where the future does not exist yet,
and bad for tasks that need a global view of a fixed document.

## Encoder-decoder

The encoder reads the source bidirectionally; the decoder generates the target
causally and reads the encoder through cross-attention. This is the right
pattern when the input and output are different sequences: translation,
summarisation, speech recognition, text-to-SQL.

The cross-attention mask is `(Tq, Tk)`: decoder queries against encoder keys. If
you accidentally pass a `(Tq, Tq)` causal mask, the shapes may still broadcast
when `Tq == Tk`, and the model will quietly attend to the wrong positions. The
shape table in `docs/shapes.md` and the decoder-block test exist to catch that.

## The decision rule I actually use

1. **Is the output a sequence that must be produced left to right?**
   If yes, decoder-only or encoder-decoder.
2. **Is the input complete before the output starts?**
   If yes and input/output are different sequences, encoder-decoder. If the
   output is a label or a tag per input position, encoder-only.
3. **Does the output need to be consumed as it arrives?**
   Then no bidirectional component at inference time, regardless of what the
   training data looked like. This is the streaming constraint that Day 16's
   BiLSTM experiment and this repository's tagging experiment both measure.
4. **Is the dataset small?**
   A smaller inductive bias often wins. On 24k characters, a 110k-parameter
   decoder-only Transformer roughly ties a 29k-parameter GRU; the matched-width
   Transformer is worse. Architecture is not a free upgrade.

## What this repository trains

A decoder-only character model, because the task is next-character prediction
and the causal mask is the thing being studied. A one-block bidirectional and
causal tagger are trained on the same synthetic task to isolate the mask. The
encoder-decoder block is implemented and shape-checked, but not trained; the
report says so rather than implying a translation experiment that did not
happen.
