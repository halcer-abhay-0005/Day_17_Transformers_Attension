# The leakage probe: what actually happened

The textbook demonstration is: remove the causal mask, train on next-token
targets, and watch the loss collapse because token `t+1` is visible at
position `t`. I ran it, and it did not collapse. This file records both the
probe that did collapse and the one that did not.

| probe | mask at evaluation | test bpc | test accuracy |
|---|---|---|---|
| same-position target | none (bidirectional) | 0.0242 | 0.998 |
| same-position target | causal | 0.0138 | 1.000 |
| next-token target | none (bidirectional) | 4.1822 | 0.235 |
| next-token target | causal | 3.3350 | 0.343 |

## Probe 1: same-position target

Trained for five epochs with `y = x`, no mask. The model can attend to the
token it is trying to predict, and the loss goes to 0.0242 bpc on test. A causal mask does not prevent this,
because the current token is always visible; masking hides the future, not
the present. The model has learned an identity map, not language.

## Probe 2: next-token target

Trained for twelve epochs with `y = x[t+1]`, no mask. The answer is visible
at the next position, but only through a position-shift attention pattern.
The model plateaued at 4.182 bpc, worse than the causal model's 2.905, and its
loss when a causal mask is applied at inference is 3.335.
It learned some language and did not find the copying shortcut in this
budget.

Why the difference: same-position copying is a self-attention identity
path, which is easy to reach from a diffuse initial attention. Next-position
copying requires query `t` to match key `t+1` for every `t` — a shift in
absolute position space. Transformers can learn it, but it is a sharper
pattern and twelve epochs on 24k characters was not enough.

## What this does and does not say

* It does **not** say bidirectional models are safe. The target is visible,
  and the tagging experiment shows a bidirectional model using the future
  when the task rewards it.
* It does **not** say the leak is impossible for next-token models. It says
  the collapse is objective- and optimisation-dependent, and quoting
  "0 bits per character" without running the experiment is not evidence.
* It does say that the mask is a promise about serving-time information, and
  the safe move is to train with the mask you will deploy.

Day 16's BiLSTM leak (0.153 bpc when a bidirectional LSTM predicts the next
character in-window) is the recurrent version of probe 2 and did collapse.
The difference is the architecture, not the principle: a backward LSTM at
position `t` starts at `t+1`, so the shift is free.
