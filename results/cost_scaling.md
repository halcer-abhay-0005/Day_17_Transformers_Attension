# Cost of attention vs recurrence

One 2-head, d=64 layer, batch 4, float64 NumPy, median of 3 runs on CPU.
The recurrence is a single `tanh` cell, so it is the cheapest possible
version of the alternative.

| T | attention ms | score elements | score matrix MB | recurrence ms | ratio |
|---|---|---|---|---|---|
| 32 | 0.14 | 8,192 | 0.1 | 0.13 | 1.1x |
| 64 | 0.31 | 32,768 | 0.3 | 0.26 | 1.2x |
| 128 | 0.84 | 131,072 | 1.0 | 0.53 | 1.6x |
| 256 | 3.47 | 524,288 | 4.2 | 1.02 | 3.4x |
| 512 | 15.47 | 2,097,152 | 16.8 | 2.08 | 7.4x |
| 1024 | 56.59 | 8,388,608 | 67.1 | 4.15 | 13.6x |

Fitted log-log slopes: attention **1.78**, recurrence **1.00**.

Reading it honestly:

* The fitted attention slope is below 2 at these lengths because the
  projections are a large constant term; by T=1024 the quadratic score
  matrix dominates and the curve is visibly bending.
* The recurrence is faster from T=64 upward in this NumPy benchmark, despite
  being sequential. That is the measured result on CPU with d=64 and small
  matmuls; it is not an argument that recurrence is faster in general. The
  point that survives a hardware change is the slope, not the milliseconds.
* The score matrix is the memory bill. It is `B*H*T*T` numbers, and it is
  materialised before the softmax. At T=1024, batch 4, 2 heads, that is
  67 MB in float64 for one layer.
* Neither number is a verdict. Attention buys parallel training and direct
  paths between distant tokens; recurrence buys constant memory per step
  and cheap streaming. The right question is which constraint binds.

