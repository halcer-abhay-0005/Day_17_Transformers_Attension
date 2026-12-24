# Pretrained model inspection: `HuggingFaceTB/SmolLM-135M`

Recorded by `scripts/inspect_pretrained.py`. Values are read from the
loaded config and tokenizer, not from memory.

## Model

| field | value |
|---|---|
| architecture | `['LlamaForCausalLM']` |
| layers / heads / width | 30 / 9 / 576 |
| context window | 2048 positions |
| vocabulary | 49152 tokens |
| activation | silu |
| norm eps | 1e-05 |
| key/value heads | 3 |
| RoPE theta | 10000.0 |
| tied embeddings | True |
| parameters | 134,515,008 |
| float32 weight size | ~538 MB |
| transformers / torch | 5.27.1 / 2.16.0 |

## Tokenizer

`GPT2Tokenizer`, vocabulary 49152, max length unbounded. BOS `<|endoftext|>`, EOS `<|endoftext|>`, PAD `None`.

`'The Time Traveller was a man of science.'` is **10 tokens** (40 characters):

| id | piece |
|---|---|
| 504 | `The` |
| 5885 | ` Time` |
| 42032 | ` Trav` |
| 9803 | `eller` |
| 436 | ` was` |
| 253 | ` a` |
| 555 | ` man` |
| 282 | ` of` |
| 2092 | ` science` |
| 30 | `.` |

The character model on this corpus has a 64-token vocabulary and needs one
token per character. This tokenizer needs 10 tokens for the same string and
has tens of thousands of them; that trade is the whole reason a subword model
can be small and still cover arbitrary text.

## Next-token distribution

Prompt `'The Time Traveller was a man of science.'`, top 8 by probability:

| token | id | probability |
|---|---|---|
| ` He` | 909 | 0.4121 |
| ` His` | 2736 | 0.0750 |
| `\n` | 198 | 0.0601 |
| ` In` | 533 | 0.0359 |
| ` It` | 657 | 0.0350 |
| ` The` | 378 | 0.0342 |
| ` As` | 1032 | 0.0154 |
| ` A` | 330 | 0.0114 |

## Attention, layer 0

| head | entropy (nats) | max weight | self weight |
|---|---|---|---|
| 0 | 1.46 | 0.348 | 0.297 |
| 1 | 1.41 | 0.399 | 0.296 |
| 2 | 1.48 | 0.343 | 0.278 |
| 3 | 0.85 | 0.702 | 0.468 |
| 4 | 1.10 | 0.557 | 0.291 |
| 5 | 0.93 | 0.616 | 0.376 |
| 6 | 1.43 | 0.359 | 0.255 |
| 7 | 1.26 | 0.483 | 0.247 |
| 8 | 1.34 | 0.397 | 0.292 |

Maximum possible entropy over 10 keys is 2.30 nats.
Layer 0 heads are mostly local; the induction-like heads that copy from
earlier occurrences live in later layers and are not what this figure shows.

![attention](../results/pretrained_attention.png)

## Generation

Greedy:

```text
The Time Traveller was a man of science. He was a scientist, a mathematician, a physicist, a chemist, a chemist, a physicist, a chemist, a physicist, a chemist, a physicist, a chemist, a physicist, a chemist
```

Sampled (temperature 0.7, top-p 0.9, seed 0):

```text
The Time Traveller was a man of science. He was an early advocate of the use of telescopes to search for the secrets of the universe, and to help to solve the problems of space exploration. He was a pioneer in the development of the atomic
```

These are recorded to show the pipeline works. Two continuations are not an
evaluation of a 135M-parameter model, and nothing here is used to rank it.

