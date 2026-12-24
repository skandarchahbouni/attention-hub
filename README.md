# 04 - Multi-head attention, vectorized (no for loop)

`B` = batch, `T` = tokens, `C` = embedding dim, `N` = number of heads, `H = C / N` = head size.
Here `B=2, T=3, C=4, N=2, H=2`.

```
x (B, T, C) -> q, k, v (B, T, C) -> split (B, N, T, H) -> attention (B, N, T, H) -> concat (B, T, C) -> W_o -> out (B, T, C)
```

Values are rounded to 2 decimals. `batch 1, head 0, token 0` is followed through each step.

## What changed from step 03

| | 03: for loop | 04: vectorized |
|---|---|---|
| `W_q`, `W_k`, `W_v` | `N` layers of `(C, H)` each | one layer of `(C, C)` each |
| heads | one after another | a dimension of the tensor: `(B, N, T, H)` |
| split | not needed | `view` + `transpose` |
| concat | `torch.cat` | `transpose` + `view` |

With the same weights, both versions give the same output.
The values below differ from step 03 only because the random weights are created in a different order.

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

## 3. Scores and weights: all heads at once

```python
scores = q @ k.transpose(-2, -1)
weights = torch.softmax(scores, dim=-1)
```

```
(2, 2, 3, 2) @ (2, 2, 2, 3) -> (2, 2, 3, 3)

                        scores                      weights
batch 0, head 0   [ 0.00,  0.26, -0.36]      [ 0.33,  0.43,  0.23]
                  [ 1.01,  0.25,  0.00]      [ 0.55,  0.25,  0.20]
                  [-0.17,  0.07, -0.15]      [ 0.31,  0.38,  0.31]

batch 0, head 1   [ 0.19, -0.28,  0.13]      [ 0.39,  0.24,  0.37]
                  [-0.14,  0.89, -0.66]      [ 0.23,  0.64,  0.14]
                  [-0.50,  0.51, -0.16]      [ 0.19,  0.53,  0.27]

batch 1, head 0   [-0.04,  0.24, -0.18]      [ 0.31,  0.42,  0.27]
                  [ 0.03,  0.17, -0.17]      [ 0.34,  0.39,  0.28]
                  [-0.53, -1.13,  1.30]      [ 0.13,  0.07,  0.80]

batch 1, head 1   [ 0.05, -0.03,  0.07]      [ 0.34,  0.31,  0.35]
                  [ 0.50,  0.20,  0.65]      [ 0.34,  0.26,  0.40]
                  [ 0.31, -0.29,  0.50]      [ 0.36,  0.20,  0.44]
```

```
weights[1, 0, 0] = [e^-0.04, e^0.24, e^-0.18] / sum
                 = [0.96, 1.27, 0.84] / 3.07
                 ≈ [0.31, 0.42, 0.27]
```

## 4. Weighted average of the values

```python
out = weights @ v
```

```
(2, 2, 3, 3) @ (2, 2, 3, 2) -> (2, 2, 3, 2)

              head 0             head 1
batch 0
  token 0  [-0.42,  0.38]     [ 0.30,  0.13]
  token 1  [-0.55,  0.41]     [ 0.59,  0.35]
  token 2  [-0.30,  0.35]     [ 0.51,  0.27]

batch 1
  token 0  [ 0.36, -0.01]     [ 0.50,  0.17]
  token 1  [ 0.32, -0.01]     [ 0.47,  0.22]
  token 2  [-1.00,  0.67]     [ 0.44,  0.26]
```

## 5. Concat the heads

```python
concat = out.transpose(1, 2).contiguous().view(B, T, C)
```

```
(2, 2, 3, 2) -> transpose (2, 3, 2, 2) -> view (2, 3, 4)

             head 0          head 1
batch 0
  token 0 [-0.42,  0.38,   0.30,  0.13]
  token 1 [-0.55,  0.41,   0.59,  0.35]
  token 2 [-0.30,  0.35,   0.51,  0.27]

batch 1
  token 0 [ 0.36, -0.01,   0.50,  0.17]
  token 1 [ 0.32, -0.01,   0.47,  0.22]
  token 2 [-1.00,  0.67,   0.44,  0.26]
```

## 6. Output projection

```python
out = self.proj(concat)
```

```
(2, 3, 4) @ (4, 4) -> (2, 3, 4)

W_o (4, 4)  [ 0.19, -0.30,  0.18,  0.25]
            [ 0.36,  0.19, -0.49, -0.32]
            [ 0.25,  0.10, -0.39, -0.29]
            [ 0.47,  0.34, -0.22, -0.13]

batch 0
  token 0  [-0.11, -0.27, -0.22, -0.15]
  token 1  [-0.03, -0.52, -0.42, -0.29]
  token 2  [ 0.00, -0.38, -0.32, -0.17]

batch 1
  token 0  [ 0.21, -0.18, -0.16,  0.04]
  token 1  [ 0.21, -0.19, -0.17,  0.02]
  token 2  [-0.25, -0.54, -0.43, -0.37]
```

```
out[1, 0, 0] = W_o row 0 · concat[1, 0]
             = (0.19)(0.36) + (-0.30)(-0.01) + (0.18)(0.50) + (0.25)(0.17)
             ≈ 0.21
```
