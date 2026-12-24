# Model card

Two models are documented here: the small character Transformer trained in this
repository, and the pretrained model inspected in Task C. They are not the same
kind of artefact and should not be compared as if they were.

## 1. `lm_transformer_d64_L2` — trained here

**What it is.** A decoder-only character-level language model: token embedding,
learned position table, two pre-LN Transformer blocks, final layer norm, linear
readout. Written in NumPy with hand-derived gradients.

| field | value |
|---|---|
| parameters | 110,400 |
| layers / heads / width | 2 / 2 / 64 |
| feed-forward width | 256 |
| context | 32 characters |
| vocabulary | 64 (62 characters, `<pad>`, `<unk>`) |
| dropout | 0.1 (embeddings, attention weights, FFN, residual) |
| weight decay | 0.01 (decoupled) |
| optimizer | Adam, lr 2e-3, 60-step warmup, cosine to 10% |
| batch | 32 |
| training data | 23,980 characters of *The Time Machine* |
| validation / test | 2,997 / 2,998 characters, contiguous blocks |
| seeds | 3 |

**Results (test split).** Bits per character: 2.905 / 2.947 / 2.905 (mean
2.919). Validation: 2.743 / 2.775 / 2.768. The Day 16 GRU at 28,928 parameters
scored 2.932 / 2.913 / 2.904 on the same split. The Transformer ties it with
about 3.8x the parameters.

The 30,656-parameter version (`d=32`) scored 3.058 / 3.127 / 3.023 on test:
worse than the GRU at a comparable size. That row is the honest answer to "does
attention win on small data?" — not at this scale.

**Intended use.** A teaching artefact: shape inspection, masking experiments,
gradient checks, an API that returns attention weights. Nothing else.

**Not intended for.** Generating anything anyone would read; any claim about
Transformers at scale; any production text generation. The samples in
`results/generation_samples.md` are there to show what 24k characters and 110k
parameters buy, which is names, punctuation and rhythm, not English.

**Known failure modes.** Repeats character loops at low temperature; loses
coherence at high temperature; cannot handle a 33rd character; overfits the
training block if dropout is removed; the test split is a later part of the same
book, so the test number includes a distribution shift.

## 2. `HuggingFaceTB/SmolLM-135M` — inspected, not trained

Task C asks for a pretrained Transformer, its tokenizer and its configuration.
This is the model that was actually run. It is a Llama-architecture decoder with
grouped-query attention and RoPE.

| field | value |
|---|---|
| architecture | `LlamaForCausalLM` |
| parameters | 134,515,008 |
| layers / heads / width | 30 / 9 / 576 |
| key/value heads | 3 (GQA) |
| context | 2,048 positions |
| vocabulary | 49,152 (byte-level BPE) |
| activation | SiLU |
| norm | RMSNorm, eps 1e-5 |
| RoPE theta | 10,000 |
| tied embeddings | yes |
| dtype used | float32 (~538 MB) |
| library | transformers 5.27.1, torch 2.16.0 |

**Tokenizer.** `GPT2Tokenizer` (byte-level BPE), vocabulary 49,152, BOS/EOS
`<|endoftext|>`, no PAD token. The sentence *"The Time Traveller was a man of
science."* is 10 tokens and 40 characters; the character model needs 40 tokens
for the same string.

**Next-token behaviour.** After that sentence, the top predictions are ` He`
(0.412), ` His` (0.075), newline (0.060), ` In` (0.036), ` It` (0.035). The
distribution is peaked and sensible.

**Attention, layer 0.** Head entropies over 10 keys are 1.41-1.48 nats against a
maximum of 2.30; self-weight is 0.28-0.30. Layer-0 heads are broadly local and
diffuse. The figure in `results/pretrained_attention.png` is one head, not a
summary of the model.

**Generation.** Greedy decoding loops after a few clauses ("a chemist, a
physicist, a chemist..."), which is a known small-model failure mode. Sampling
at temperature 0.7 / top-p 0.9 produces a coherent paragraph about telescopes
and atomic research. Both are recorded verbatim in
`results/pretrained_inference.md`; two samples are not an evaluation.

**Why not GPT-2.** The first run used `gpt2` (124.4M parameters, 12 layers, 12
heads, 768 width, 50,257 BPE tokens). It loaded and its loss on coherent text
was normal, but greedy decoding collapsed into repeated phrases, and the
next-token distribution after "The Time Traveller " put 72% on a non-breaking
space. A hand-written NumPy forward pass reproduced the same logits, so this was
not a framework bug and not a shape bug in the inspection script. SmolLM-135M
was substituted because it generates coherently on the same prompts. The GPT-2
configuration is still recorded here as a data point; the numbers from that run
were not used.

## What neither model tells you

Nothing here supports a claim about "Transformers" in general. One is 110k
parameters on 24k characters; the other is 135M parameters trained by someone
else on a corpus nobody in this repository has seen. The measurements are
measurements of these two artefacts on these inputs.
