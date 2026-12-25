# 07 - Masked multi-head self-attention (padding)

`B` = batch, `T` = tokens, `C` = embedding dim, `N` = number of heads, `H = C / N` = head size.
Here `B=2, T=3, C=4, N=2, H=2`.

```
x (B, T, C) -> q, k, v -> split (B, N, T, H) -> scores (B, N, T, T) -> MASK -> softmax -> out -> concat -> W_o -> (B, T, C)
mask (B, T) ------------------------------------------------------------^
```

No token may attend to a padding token.
Values are rounded to 2 decimals. `batch 1, head 0` is followed through each step.

## What changed from step 06

| | 06: causal | 07: padding mask |
|---|---|---|
| call | `forward(x, causal)` | `forward(x, causal, mask)` |
| mask shape | `(T, T)`, built inside | `(B, T)`, given by the caller |
| masks out | later tokens | padding tokens |
| differs between batches | no | yes |

Both can be used together. The example below uses the padding mask alone (`causal=False`),
so compare the values with step 04.

## 0. Input

```
x (2, 3, 4)

batch 0
  token 0  [-1.13, -1.15, -0.25, -0.43]
  token 1  [ 0.85,  0.69, -0.32, -2.12]
  token 2  [ 0.47, -0.16,  1.44,  0.27]

batch 1
  token 0  [ 0.17,  0.87, -0.14, -0.11]
  token 1  [ 0.93,  1.26,  2.00,  0.05]
  token 2  [ 0.62, -0.41, -0.84, -2.32]
```

## 1. Projections: all heads in one matrix

```python
q = self.query(x)   # same for key and value
```

```
(2, 3, 4) @ (4, 4) -> (2, 3, 4)

             W_q                             W_k                             W_v
head 0  [ 0.03, -0.26,  0.08, -0.47]   [ 0.09, -0.39, -0.35, -0.26]   [ 0.20,  0.41,  0.44,  0.44]
head 0  [-0.36, -0.26,  0.32,  0.29]   [ 0.23,  0.20, -0.30,  0.15]   [ 0.10, -0.43,  0.05, -0.31]
head 1  [-0.22, -0.02,  0.32,  0.50]   [ 0.27, -0.06,  0.02,  0.12]   [-0.47,  0.44,  0.38, -0.50]
head 1  [ 0.20,  0.07,  0.34, -0.29]   [ 0.31,  0.48, -0.39, -0.18]   [ 0.09, -0.08, -0.08, -0.23]
```

```
                  q                              k                              v
             head 0        head 1           head 0        head 1           head 0        head 1
batch 0
  token 0 [ 0.45,  0.50, -0.03, -0.26]   [ 0.54, -0.48, -0.29, -0.73]   [-1.00,  0.51,  0.13,  0.11]
  token 1 [ 0.81, -1.20, -1.35,  0.73]   [ 0.47,  0.11, -0.06,  1.10]   [-0.62,  0.43,  0.85,  0.53]
  token 2 [ 0.05,  0.40,  0.49,  0.49]   [-0.46, -0.31,  0.20, -0.54]   [ 0.77,  0.10,  0.13, -0.12]

batch 1
  token 0 [-0.18, -0.36, -0.15,  0.08]   [-0.24,  0.24, -0.03,  0.55]   [ 0.28, -0.34,  0.31, -0.02]
  token 1 [-0.15, -0.01,  0.44,  0.93]   [-1.11, -0.12,  0.22,  0.11]   [ 1.60, -0.38,  0.86, -0.20]
  token 2 [ 1.13, -1.06, -1.55,  0.49]   [ 1.11, -0.04, -0.09,  0.74]   [-1.44,  0.93,  0.36,  0.69]
```

## 2. Split into heads

```python
t = t.view(B, T, N, H)   # cut each row of 4 into 2 heads of 2
t = t.transpose(1, 2)    # move the head dim before the token dim
```

```
(2, 3, 4) -> view (2, 3, 2, 2) -> transpose (2, 2, 3, 2)

q, batch 1

before                              view                              transpose
token 0 [-0.18, -0.36, -0.15, 0.08]   token 0 [[-0.18, -0.36],          head 0  token 0 [-0.18, -0.36]
                                                [-0.15,  0.08]]                 token 1 [-0.15, -0.01]
token 1 [-0.15, -0.01,  0.44, 0.93]   token 1 [[-0.15, -0.01],                  token 2 [ 1.13, -1.06]
                                                [ 0.44,  0.93]]         head 1  token 0 [-0.15,  0.08]
token 2 [ 1.13, -1.06, -1.55, 0.49]   token 2 [[ 1.13, -1.06],                  token 1 [ 0.44,  0.93]
                                                [-1.55,  0.49]]                 token 2 [-1.55,  0.49]
```

## 3. The padding mask (new)

```python
mask = torch.tensor([[True, True, True],
                     [True, True, False]])   # last token of batch 1 is padding
out = attention(x, mask=mask)
```

```python
key_mask = mask[:, None, None, :]            # (B, 1, 1, T)
scores = scores.masked_fill(~key_mask, float("-inf"))
```

```
(2, 3) -> (2, 1, 1, 3), broadcast to (2, 2, 3, 3): same mask for every head and every query

              k 0    k 1    k 2
batch 0   [ True,  True,  True]
batch 1   [ True,  True, False]
```

## 4. Masked scores: the padding column is -inf

```
(2, 2, 3, 3)
                        masked scores
batch 0, head 0   [ 0.00,  0.26, -0.36]
                  [ 1.01,  0.25,  0.00]
                  [-0.17,  0.07, -0.15]

batch 0, head 1   [ 0.19, -0.28,  0.13]
                  [-0.14,  0.89, -0.66]
                  [-0.50,  0.51, -0.16]

batch 1, head 0   [-0.04,  0.24,  -inf]
                  [ 0.03,  0.17,  -inf]
                  [-0.53, -1.13,  -inf]

batch 1, head 1   [ 0.05, -0.03,  -inf]
                  [ 0.50,  0.20,  -inf]
                  [ 0.31, -0.29,  -inf]
```

## 5. Weights: softmax on each row

```python
weights = torch.softmax(scores, dim=-1)   # e^-inf = 0
```

```
                        weights
batch 0, head 0   [ 0.33,  0.43,  0.23]
                  [ 0.55,  0.25,  0.20]
                  [ 0.31,  0.38,  0.31]

batch 0, head 1   [ 0.39,  0.24,  0.37]
                  [ 0.23,  0.64,  0.14]
                  [ 0.19,  0.53,  0.27]

batch 1, head 0   [ 0.43,  0.57,  0.00]
                  [ 0.47,  0.53,  0.00]
                  [ 0.64,  0.36,  0.00]

batch 1, head 1   [ 0.52,  0.48,  0.00]
                  [ 0.57,  0.43,  0.00]
                  [ 0.64,  0.36,  0.00]
```

```
weights[1, 0, 0] = [e^-0.04, e^0.24, e^-inf] / sum
                 = [0.96, 1.27, 0] / 2.23
                 ≈ [0.43, 0.57, 0.00]
```

## 6. Weighted average of the values

```python
out = weights @ v   # (2, 2, 3, 2)
```

```
              head 0             head 1
batch 0
  token 0  [-0.42,  0.38]     [ 0.30,  0.13]
  token 1  [-0.55,  0.41]     [ 0.59,  0.35]
  token 2  [-0.30,  0.35]     [ 0.51,  0.27]

batch 1
  token 0  [ 1.04, -0.36]     [ 0.58, -0.11]
  token 1  [ 0.99, -0.36]     [ 0.55, -0.10]
  token 2  [ 0.75, -0.35]     [ 0.51, -0.08]   <- padding
```

```
out[1, 0, 0] = 0.43 * v0  +  0.57 * v1  +  0 * v2   (batch 1, head 0, token 0)
             ≈ [1.04, -0.36]
```

## 7. Concat and output projection

```
(2, 2, 3, 2) -> concat (2, 3, 4) -> @ W_o (4, 4) -> (2, 3, 4)

                       masked                        step 04 (no mask)
batch 0
  token 0  [-0.11, -0.27, -0.22, -0.15]     [-0.11, -0.27, -0.22, -0.15]
  token 1  [-0.03, -0.52, -0.42, -0.29]     [-0.03, -0.52, -0.42, -0.29]
  token 2  [ 0.00, -0.38, -0.32, -0.17]     [ 0.00, -0.38, -0.32, -0.17]

batch 1
  token 0  [ 0.38,  0.05,  0.03,  0.25]     [ 0.21, -0.18, -0.16,  0.04]
  token 1  [ 0.37,  0.05,  0.02,  0.24]     [ 0.21, -0.19, -0.17,  0.02]
  token 2  [ 0.32, -0.02, -0.02,  0.14]     [-0.25, -0.54, -0.43, -0.37]   <- padding
```

Batch 0 has no padding, so it is unchanged.
The padding token still gets an output row: ignore it downstream (for example in the loss).

With `causal=True`, use right padding: a left-padded row would be fully masked, and softmax would return `nan`.
