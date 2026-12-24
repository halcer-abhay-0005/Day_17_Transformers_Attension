# Limitations

Short version: one novella, one corpus, two layers, two heads, 32-token context,
a synthetic tagging task, an emulated streaming mode, and a pretrained model that
was inspected but never fine-tuned. The numbers are measurements of this setup,
not claims about Transformers in general.

## Data and scale

* **29,975 characters of one book.** Character-level, 64-token vocabulary. The
  test split is a later part of the same book, so it is a distribution shift, not
  a fresh domain.
* **Contiguous splits, not random characters.** Random splitting would put a
  window's continuation in the test set. The cost is that the three splits are
  not exchangeable.
* **32-token context.** The learned position table has 32 rows; a longer input
  raises an error. There is no sliding window, interpolation, RoPE or ALiBi.
* **Two layers, two heads, d=64.** Chosen by a small sweep, not a search. The
  four-head version was worse on validation; that is one corpus, not a law.

## Comparisons

* **The main Transformer is not parameter-matched to the GRU.** 110k versus
  29k. The d=32 model (31k) is the closer comparison, and it is worse. The report
  states both rather than quoting only the favourable one.
* **Three seeds per width.** Enough to see the spread, not enough for a
  confidence interval worth quoting to three decimals.
* **Dropout was added after the first sweep.** The GRU baseline did not use
  dropout. The comparison is therefore "Transformer with the regularisation it
  needed to train on this corpus" versus "GRU as Day 16 trained it", which is
  practical but not a controlled architecture experiment.

## Tagging and streaming

* **Synthetic task.** Last-occurrence labelling is designed to require the
  future. Real tagging tasks have a mix of local and global dependencies, and the
  size of the offline/streaming gap will differ.
* **One block.** The prefix-mask streaming emulation is exact for one block. For
  a deeper model, later layers would see earlier-layer outputs computed with
  future information, and the emulated streaming number would be optimistic.
* **The gap is a measurement, not a universal constant.** It depends on the
  task, the depth and the training distribution.

## Pretrained inspection

* **Inference only.** GPT-2 was loaded, tokenised, prompted, and its attention
  was read. No fine-tuning, no benchmark, no claim about quality.
* **Two generations are not an evaluation.** They are recorded to show the
  pipeline works.
* **Attention maps are not explanations.** A head's weights show where it reads,
  not why the output changed. Layer 0 heads are mostly local; the interesting
  induction behaviour is in later layers and is not what the figure shows.

## Engineering

* **NumPy, float64, CPU.** Training is minutes, not hours, because the model is
  tiny. The wall-clock comparison in `results/cost_scaling.md` is specific to
  this machine and this BLAS; the slopes are more portable than the milliseconds.
* **No KV cache in the API.** `/generate` recomputes the window for each token,
  which is fine at 32 characters and would be wasteful at 32k.
* **The ticket store is in memory.** Restarting the process resets it. No
  database, no auth, no concurrency control. The request-body rules are the
  exercise.
* **No weight tying.** GPT-2 ties the embedding and the readout; this model does
  not. It is a small parameter saving and a possible regulariser, not a bug.
