# One attention step, by hand

Three tokens, `d_k = 2`. The point of the tiny width is that every number
below can be checked with a calculator.

## Q (3 x 2)

```text
[[1. 0.]
 [0. 1.]
 [1. 1.]]
```

## K (3 x 2)

```text
[[ 1.  0.]
 [ 0.  1.]
 [ 1. -1.]]
```

## V (3 x 2)

```text
[[1. 2.]
 [3. 4.]
 [5. 6.]]
```

## scores = Q K^T (3 x 3)

```text
[[ 1.  0.  1.]
 [ 0.  1. -1.]
 [ 1.  1.  0.]]
```

## scores / sqrt(d_k), d_k=2 (3 x 3)

```text
[[ 0.707  0.     0.707]
 [ 0.     0.707 -0.707]
 [ 0.707  0.707  0.   ]]
```

## softmax rows (3 x 3)

```text
[[0.401 0.198 0.401]
 [0.284 0.576 0.14 ]
 [0.401 0.401 0.198]]
```

## output = weights V (3 x 2)

```text
[[3.    4.   ]
 [2.712 3.712]
 [2.593 3.593]]
```

## What to notice

* Row 0 of the scores is `[1, 0, 1]`: token 0 compares itself and token 2
  equally, and ignores token 1.
* Dividing by `sqrt(2)` keeps the softmax from saturating. Without it the
  same row would be `[1, 0, 1]` before softmax, and a `d_k=64` dot product
  would routinely reach ±8, where softmax is nearly one-hot.
* Each row of the weight matrix sums to 1, and the output row is a convex
  combination of the three value rows. Attention cannot invent a value; it
  can only mix the ones present.
* There is no position in this calculation. Permute the three tokens and the
  output rows permute with them; that is the property the positional
  encoding exists to break.
