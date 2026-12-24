# 02 - Single-head attention with Q, K, V projections

`B` = batch, `T` = tokens, `C` = embedding dim, `H` = head size. Here `B=2, T=3, C=4, H=2`.

```
x (B, T, C)  ->  q, k, v (B, T, H)  ->  scores (B, T, T)  ->  weights (B, T, T)  ->  out (B, T, H)
```

Each batch is computed independently. Values are rounded to 2 decimals.
`batch 1, token 0` is followed through each step.

## What changed from step 01

| | 01: no projection | 02: Q, K, V |
|---|---|---|
| scores | `x @ x.T` | `q @ k.T` |
| output | `weights @ x` | `weights @ v` |
| output shape | `(B, T, C)` | `(B, T, H)` |
| learned parameters | none | `W_q`, `W_k`, `W_v` |
| scores symmetric | yes | no |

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

## 1. Projections: q, k, v (new)

```python
q = self.query(x)   # x @ W_q.T
k = self.key(x)     # x @ W_k.T
v = self.value(x)   # x @ W_v.T
```

```
(2, 3, 4) @ (4, 2) -> (2, 3, 2)

W_q (2, 4)  [ 0.03, -0.26,  0.08, -0.47]
            [-0.36, -0.26,  0.32,  0.29]

W_k (2, 4)  [-0.22, -0.02,  0.32,  0.50]
            [ 0.20,  0.07,  0.34, -0.29]

W_v (2, 4)  [ 0.09, -0.39, -0.35, -0.26]
            [ 0.23,  0.20, -0.30,  0.15]

batch 0        q                k                v
  token 0 [ 0.45,  0.50]   [-0.03, -0.26]   [ 0.54, -0.48]
  token 1 [ 0.81, -1.20]   [-1.35,  0.73]   [ 0.47,  0.11]
  token 2 [ 0.05,  0.40]   [ 0.49,  0.49]   [-0.46, -0.31]

batch 1        q                k                v
  token 0 [-0.18, -0.36]   [-0.15,  0.08]   [-0.24,  0.24]
  token 1 [-0.15, -0.01]   [ 0.44,  0.93]   [-1.11, -0.12]
  token 2 [ 1.13, -1.06]   [-1.55,  0.49]   [ 1.11, -0.04]
```

```
q[1, 0, 0] = W_q row 0 · x[1, 0]
           = (0.03)(0.17) + (-0.26)(0.87) + (0.08)(-0.14) + (-0.47)(-0.11)
           ≈ -0.18
```

## 2. Scores: every query against every key

```python
scores = q @ k.transpose(-2, -1)
```

```
(2, 3, 2) @ (2, 2, 3) -> (2, 3, 3)

batch 0    k 0    k 1    k 2
  q 0    [ -0.14, -0.24,  0.46]
  q 1    [  0.29, -1.97, -0.19]
  q 2    [ -0.11,  0.23,  0.22]

batch 1    k 0    k 1    k 2
  q 0    [  0.00, -0.42,  0.10]
  q 1    [  0.02, -0.08,  0.23]
  q 2    [ -0.26, -0.49, -2.28]
```

```
scores[1, 0, 1] = q of token 0 · k of token 1   (batch 1)
                = (-0.18)(0.44) + (-0.36)(0.93)
                ≈ -0.42
```

## 3. Weights: softmax on each row

```python
weights = torch.softmax(scores, dim=-1)
```

```
(2, 3, 3) -> (2, 3, 3)

batch 0    tok 0  tok 1  tok 2
  token 0 [  0.27,  0.24,  0.49]   sum = 1
  token 1 [  0.58,  0.06,  0.36]   sum = 1
  token 2 [  0.26,  0.37,  0.37]   sum = 1

batch 1    tok 0  tok 1  tok 2
  token 0 [  0.36,  0.24,  0.40]   sum = 1
  token 1 [  0.32,  0.29,  0.39]   sum = 1
  token 2 [  0.52,  0.41,  0.07]   sum = 1
```

```
weights[1, 0] = [e^0.00, e^-0.42, e^0.10] / (e^0.00 + e^-0.42 + e^0.10)
              = [1.00, 0.66, 1.11] / 2.77
              ≈ [0.36, 0.24, 0.40]
```

## 4. Output: weighted average of the values

```python
out = weights @ v
```

```
(2, 3, 3) @ (2, 3, 2) -> (2, 3, 2)

batch 0
  token 0  [ 0.03, -0.26]
  token 1  [ 0.18, -0.38]
  token 2  [ 0.14, -0.20]

batch 1
  token 0  [ 0.09,  0.04]
  token 1  [ 0.04,  0.02]
  token 2  [-0.51,  0.07]
```

```
out[1, 0] = 0.36 * v0  +  0.24 * v1  +  0.40 * v2   (batch 1)
          ≈ [0.09, 0.04]
```

