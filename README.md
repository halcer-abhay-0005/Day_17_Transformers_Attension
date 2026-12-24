# Day 17 — Attention and Transformers, from the equation to a working decoder

A character-level Transformer written from scratch in NumPy: scaled dot-product
attention, multi-head projections, pre-LN blocks, causal masking, hand-derived
backprop, and the experiments that make the architecture's claims checkable.
Plus part 3 of the FastAPI track (request bodies and response models) serving
the trained model.

This follows Day 16's gated RNN. The point of staying in NumPy is the same as
then: the shapes and the gradients should be visible, not hidden behind
`nn.TransformerEncoder`. Everything under `src/` runs without a deep-learning
framework; torch/transformers are an optional extra used only to inspect a
pretrained model.

## The short version

On the same 30k characters of *The Time Machine* and the same split as Day 16,
a 110,400-parameter decoder-only Transformer reaches **2.905 / 2.947 / 2.905
bits per character** on test (mean 2.919). Day 16's 28,928-parameter GRU scored
2.932 / 2.913 / 2.904 (mean 2.916). **They tie, and the Transformer uses 3.8x
the parameters.** The 30,656-parameter Transformer is worse than the GRU
(3.058 / 3.127 / 3.023). Attention did not win on small data; it caught up.

A one-block bidirectional tagger scores **0.971 accuracy / 0.922 positive
recall** on the last-occurrence task, and **0.730 / 0.402** when the future is
removed at inference. The causal tagger scores 0.796 / 0.597 both times. That is
the price of training on information that will not be there at serving time.

With the position table switched off, the encoder is exactly
permutation-equivariant: `max |f(Px) - P f(x)| = 1.33e-15` against 2.74 with
positions on. Zeroing the trained table at inference costs **0.91 bpc**
(2.905 → 3.816).

The textbook leak demo did not go as planned: a bidirectional model trained on
next-token targets **did not** collapse (4.18 bpc), because copying `t+1`
requires a position shift. A same-position target collapsed to **0.024 bpc**.
Day 16's BiLSTM collapsed to 0.153 bpc because its backward scan makes the shift
free. The full record is in `results/leakage.md`.

The attention cost measurement fits a log-log slope of **1.78** against
**1.00** for a NumPy recurrence; at `T=1024` one attention layer took 56.6 ms
against 4.2 ms for the recurrence. The quadratic term is real, and on this CPU
it is already the dominant cost.

## Results

### Language model

Corpus 29,975 characters, vocabulary 64, block 32. Contiguous splits:
23,980 / 2,997 / 2,998 characters, 750 / 187 / 187 windows. Three seeds per
width, early stopping on validation bpc with the best weights restored.

| model | params | best epoch | val bpc | test bpc | test acc | train time |
|---|---|---|---|---|---|---|
| Transformer d=64 L=2 H=2 | 110,400 | 84 / 87 / 78 | 2.743 / 2.775 / 2.768 | 2.905 / 2.947 / 2.905 | 0.423 / 0.414 / 0.426 | 83–93 s |
| Transformer d=32 L=2 H=2 | 30,656 | 119 / 120 / 119 | 2.921 / 2.957 / 2.878 | 3.058 / 3.127 / 3.023 | 0.388 / 0.371 / 0.390 | 55 s |

![Validation and training curves](results/lm_curves.png)

The full comparison, including Day 16's rows on the same split, is
`results/vs_day16.md`:

| model | params | test bpc |
|---|---|---|
| 4-gram baseline | — | 3.405 |
| LSTM h=64 (Day 16) | 37,184 | 2.976 / 2.983 / 3.000 |
| GRU h=64 (Day 16) | 28,928 | 2.932 / 2.913 / 2.904 |
| Transformer d=32 | 30,656 | 3.058 / 3.127 / 3.023 |
| Transformer d=64 | 110,400 | 2.905 / 2.947 / 2.905 |

#### How I got there, because the first answer was wrong

The first configuration was four heads, block 64, no dropout. It reached 3.64
bpc on validation and overfit by epoch 15. Dropping to block 32 helped (more
windows, shorter position table), dropout 0.1 did most of the work, and two
heads beat four:

| change | val bpc |
|---|---|
| 4 heads, T=64, no dropout | 3.64 |
| 2 heads, T=32, no dropout | 3.19 |
| 2 heads, T=32, dropout 0.1, weight decay 0.01 | **2.74** |

The 4-head model was not undertrained; it was worse on validation at every
epoch after the first few. On 24k characters, fewer heads is a regulariser. That
is a fact about this corpus, not a recommendation.

### Attention heads and positions

![Attention maps](results/attention_maps.png)

The figure is the trained model's two layers × two heads on *"The Time
Traveller "* (row = query, column = key). Layer 0 heads are broad and local;
layer 1 heads are sharper and some put most of their mass near the diagonal.
`results/attention_heads.csv` has entropy, max weight, self weight and expected
distance per head. None of this is an explanation of the model — a head can have
a clean pattern and be functionally irrelevant — but it is the behaviour the
weights actually produce.

The position experiment is the crisp one:

| test | value |
|---|---|
| max \|f(perm x) − perm f(x)\|, positions off | **1.33e-15** |
| max \|f(perm x) − perm f(x)\|, positions on | **2.74** |
| test bpc with positions | 2.905 |
| test bpc with the table zeroed | 3.816 |

The first row is exact equivariance to float round-off. The last row is how much
the trained model relies on the table: 0.91 bpc, about a third of the gap
between the model and a trigram.

### Causal vs bidirectional

Last-occurrence labelling: 24 symbols from an 8-symbol alphabet, label 1 when
the symbol never appears again later in the window. Positives 31.9%, majority
accuracy 0.681.

| model | params | offline acc | offline recall | streaming acc | streaming recall |
|---|---|---|---|---|---|
| bidirectional (2 seeds) | 13,858 | **0.971** | **0.922** | 0.730 | 0.402 |
| causal (2 seeds) | 13,858 | 0.796 | 0.597 | 0.796 | 0.597 |

![Masks](results/attention_masks.png)

Streaming keeps the weights and swaps in a prefix mask. Because the model is one
block deep, that is exactly the per-position causal computation, not an
approximation. The causal model's two rows are identical by construction.

This mirrors Day 16 almost exactly: forward LSTM 0.798 / 0.578, BiLSTM 0.956 /
0.891 offline and 0.682 / 0.378 streaming. The architecture changed; the
masking lesson did not.

### The leak probes

| probe | mask at evaluation | test bpc |
|---|---|---|
| same-position target (`y = x`) | none | **0.024** |
| same-position target | causal | 0.014 |
| next-token target (`y = x[t+1]`) | none | 4.182 |
| next-token target | causal | 3.335 |

The same-position target is the trivial answer key: self-attention reads the
token it is predicting, and a causal mask does not stop it because the present
is always visible. The next-token target is the one everyone warns about, and it
did **not** collapse in twelve epochs. The difference is the position shift:
`q_t` must match `k_{t+1}` for every `t`, which absolute position embeddings
make awkward. The risk is structural; the collapse is not automatic. Details and
the honest post-mortem are in `results/leakage.md`.

### Cost

![Cost scaling](results/cost_scaling.png)

One 2-head, d=64 layer, batch 4, float64 NumPy, median of 3:

| T | attention ms | score MB | recurrence ms | ratio |
|---|---|---|---|---|
| 32 | 0.14 | 0.1 | 0.14 | 1.0x |
| 128 | 0.89 | 1.0 | 0.52 | 1.7x |
| 512 | 13.27 | 16.8 | 2.19 | 6.1x |
| 1024 | 56.59 | 67.1 | 4.15 | 13.6x |

Fitted slopes: attention **1.78**, recurrence **1.00**. The attention slope is
below 2 at these lengths because projections are a large constant term; the
quadratic score matrix dominates by 1024. The recurrence is faster at every
length here, which is the measured CPU result, not a general claim.

### Pretrained inspection

`HuggingFaceTB/SmolLM-135M`: 134,515,008 parameters, 30 layers, 9 heads, width
576, 3 key/value heads (GQA), 2,048 positions, 49,152-token byte-level BPE,
SiLU, RMSNorm, RoPE theta 10,000, tied embeddings. The sentence *"The Time
Traveller was a man of science."* is 10 tokens and 40 characters; the character
model needs 40 tokens for the same string.

After that sentence the top predictions are ` He` (0.412), ` His` (0.075),
newline (0.060), ` In` (0.036). Layer-0 head entropies are 1.41–1.48 nats against
a maximum of 2.30. The record is `results/pretrained_inference.md` and
`.json`; the attention map is `results/pretrained_attention.png`.

Why not GPT-2: it loaded, and its loss on coherent text was normal, but greedy
decoding collapsed into repeated phrases and the next-token distribution after
"The Time Traveller " put 72% on a non-breaking space. A hand-written NumPy
forward reproduced the same logits, so it was not a framework or shape bug.
SmolLM-135M generated coherently on the same prompts, so it is the model that
was used. The GPT-2 configuration is still recorded in `docs/model_card.md`.

## Things that did not go as expected

* **The next-token leak did not collapse.** The standard demonstration assumes
  a bidirectional model will learn to copy `t+1`. It did not in twelve epochs.
  The same-position probe did collapse instantly. I wrote down both instead of
  quoting the folklore.
* **Four heads were worse than two** at every epoch, not just at the end.
* **Block 64 was worse than block 32** (3.10 vs 2.84 with dropout), which I did
  not expect: more context and fewer windows lost to the reduced number of
  training sequences.
* **Dropout was not optional.** Without it, the model overfit before epoch 15
  and never reached 3.0 bpc. The GRU baseline did not need it, which makes the
  comparison "Transformer with the regularisation it needed", not a controlled
  architecture experiment. The report says so.
* **GPT-2 was degenerate in this environment.** Details above. Swapping models
  was the fix; pretending the first run was fine would not have been.

## Quickstart

Requires Python 3.10+ (built on 3.15.2). NumPy, matplotlib, FastAPI, pytest.

```bash
make setup          # python3 -m venv .venv && pip install -r requirements.txt
make data           # verify/download the corpus (committed copy works offline)
make train          # 5 runs, ~6 min on CPU
make leak           # the two leakage probes, ~30 s
make evaluate       # baselines, position ablation, samples, figures
make shapes         # results/attention_example.md and shape_walkthrough.md
make cost           # attention vs recurrence timing
make tagger         # causal vs bidirectional study, ~1 min
make diagram        # results/architecture.png (+ .svg)
make test           # 45 tests, incl. finite-difference gradient checks
make api            # http://127.0.0.1:8017/docs
make smoke          # 14 real requests + 422 bodies -> results/api_smoke.log
```

`make pretrained` is optional and needs
`pip install -r requirements-pretrained.txt` plus ~540 MB of weights.

Every run is seeded. The CSVs and markdown in `results/` are outputs of these
commands, not hand-edited tables.

## API

`src/attn_lab/api.py`, served by `scripts/serve.py`. The served checkpoint is the
lowest validation bpc in `results/lm_summary.csv` (currently
`lm_transformer_d64_L2_seed0`).

| endpoint | what it demonstrates |
|---|---|
| `GET /health` | liveness independent of the model artefact |
| `GET /model/info` | checkpoint, shape, parameters, val/test bpc |
| `POST /generate` | JSON body with bounded `temperature`, `n_tokens`, `top_k` |
| `POST /attention` | body selects layer/head; returns one head's attention matrix |
| `POST /tickets` | `TicketIn` body, 201, returns the narrower `TicketOut` |
| `GET /tickets?priority=High&limit=2` | enum + bounded query params |
| `GET /tickets/{id}` | typed path param, 404 for a missing id |
| `PATCH /tickets/{id}` | partial body, `exclude_unset=True` |

The request-body exercise:

```bash
curl -s -X POST localhost:8017/tickets \
  -H 'content-type: application/json' \
  -d '{"title":"Mask leaks a position","description":"  ","priority":"High","owner":"ml-platform"}'
# -> 422, detail[0].loc = ["body","description"], type = "value_error"

curl -s -X POST localhost:8017/tickets \
  -H 'content-type: application/json' \
  -d '{"title":"Mask leaks a position","description":"Causal mask starts at k=0.","priority":"High","owner":"ml-platform"}'
# -> 201, TicketOut with id/status/created_at, no reporter_email, no internal_notes
```

`results/api_smoke.log` contains 14 real request/response pairs, including three
validation failures and an unknown-field rejection.

## Layout

```
data/          corpus.txt (committed), corpus_meta.json
models/        Transformer checkpoints, tagger checkpoints, vocab.json
results/       metrics, curves, samples, ablations, figures, smoke log
docs/          study notes, viva answers, shapes, model card, limitations
scripts/       prepare_corpus, train_lm, leakage_demo, evaluate_lm,
               shape_walkthrough, attention_experiments, train_tagger,
               make_diagram, inspect_pretrained, serve, api_smoke
src/attn_lab/  nn, attention, block, model, data, train, metrics,
               sampling, baselines, probe, tagger, api
tests/         attention gradients, model masking, data alignment,
               tagger control, API contract
```

`src/attn_lab/attention.py` and `block.py` are the parts worth reading: forward,
cache, backward, with the derivations in comments. `tests/test_attention.py` and
`test_model.py` check every parameter block against central differences.

## Design decisions

* **NumPy, no framework.** The learning goal is the tensor algebra and the
  backward pass; the gradient checks are the point. The pretrained inspection is
  the one place where a framework is the right tool.
* **Character-level, 32-token context.** Small vocabulary, no OOV, readable
  samples, and the same split as Day 16 so the comparison is honest.
* **Pre-LN.** The residual stream is never normalised in place, which makes the
  gradient path a sum of identities and removes the need for a long warmup.
* **Two heads, not four.** Chosen on validation after four heads underperformed.
  Test was not used to choose.
* **Dropout and decoupled weight decay.** Added because the first sweep
  overfit; the cost is that the GRU comparison is no longer purely controlled.
* **One block in the tagger.** The prefix-mask streaming emulation is exact for
  one block. With two, the result would be optimistic, and the limitation is
  written down rather than hidden.
* **Separate `TicketIn` and `TicketOut`.** Internal fields do not leak by
  default, the input rejects server-assigned fields, and the OpenAPI schema
  shows the contract. The check question is answered in
  `docs/fastapi_request_bodies.md`.

## Limitations

Short version: one novella, one layer depth for the tagger, 32-token context,
three seeds per width, synthetic tagging, emulated streaming, in-memory ticket
store, and a pretrained model that was inspected but never fine-tuned. The
Transformer/GRU comparison is not parameter-matched at d=64; the d=32 row is the
closer one and it loses. Full list in `docs/limitations.md`.

## Study notes

* `docs/attention_math.md` — Q/K/V, scaling, softmax, masks, complexity
* `docs/architecture.md` — the block, pre-LN, residuals, parameter budget
* `docs/shapes.md` — every tensor shape, by hand
* `docs/architectures_vs_tasks.md` — encoder-only, decoder-only, encoder-decoder
* `docs/positional_information.md` — equivariance, learned vs sinusoidal, ablation
* `docs/causal_vs_bidirectional.md` — masks, streaming, the tagging experiment
* `docs/tradeoffs.md` — recurrence vs attention, with the measured numbers
* `docs/fastapi_request_bodies.md` — bodies, validators, response models, the check question
* `docs/model_card.md` — both models, intended and unintended use
* `docs/viva_answers.md` — the five viva questions, answered without notes
* `docs/limitations.md` — what this work cannot support
