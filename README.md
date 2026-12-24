# 03 - Multi-head attention, naive (for loop)

`B` = batch, `T` = tokens, `C` = embedding dim, `N` = number of heads, `H = C / N` = head size.
Here `B=2, T=3, C=4, N=2, H=2`.

```
x (B, T, C) -> head 0 (B, T, H) --\
            -> head 1 (B, T, H) ---> concat (B, T, C) -> W_o -> out (B, T, C)
```

Values are rounded to 2 decimals. `batch 1, token 0` is followed through each step.

## What changed from step 02

| | 02: single head | 03: multi-head |
|---|---|---|
| heads | 1 | `N`, run in a for loop |
| `W_q`, `W_k`, `W_v` | one set | one set per head |
| concat + `W_o` | no | yes |
| output shape | `(B, T, H)` | `(B, T, C)` |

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

## 1. The loop

```python
head_outputs = []
for head in self.heads:
    head_outputs.append(head(x))   # (B, T, H)
```

Every head gets the same `x` and has its own weights.

## 2. Head 0 (same values as step 02)

```
W_q (2, 4)  [ 0.03, -0.26,  0.08, -0.47]
            [-0.36, -0.26,  0.32,  0.29]
W_k (2, 4)  [-0.22, -0.02,  0.32,  0.50]
            [ 0.20,  0.07,  0.34, -0.29]
W_v (2, 4)  [ 0.09, -0.39, -0.35, -0.26]
            [ 0.23,  0.20, -0.30,  0.15]
```

```
q = x @ W_q.T,  k = x @ W_k.T,  v = x @ W_v.T      (2, 3, 4) -> (2, 3, 2)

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
scores = q @ k.T  (2, 3, 3)         weights = softmax(scores)  (2, 3, 3)

batch 0
  token 0 [-0.14, -0.24,  0.46]     [ 0.27,  0.24,  0.49]
  token 1 [ 0.29, -1.97, -0.19]     [ 0.58,  0.06,  0.36]
  token 2 [-0.11,  0.23,  0.22]     [ 0.26,  0.37,  0.37]

batch 1
  token 0 [ 0.00, -0.42,  0.10]     [ 0.36,  0.24,  0.40]
  token 1 [ 0.02, -0.08,  0.23]     [ 0.32,  0.29,  0.39]
  token 2 [-0.26, -0.49, -2.28]     [ 0.52,  0.41,  0.07]
```

```
out_0 = weights @ v   (2, 3, 2)

batch 0                    batch 1
  token 0  [ 0.03, -0.26]    token 0  [ 0.09,  0.04]
  token 1  [ 0.18, -0.38]    token 1  [ 0.04,  0.02]
  token 2  [ 0.14, -0.20]    token 2  [-0.51,  0.07]
```

## 3. Head 1

```
W_q (2, 4)  [ 0.27, -0.06,  0.02,  0.12]
            [ 0.31,  0.48, -0.39, -0.18]
W_k (2, 4)  [ 0.20,  0.41,  0.44,  0.44]
            [ 0.10, -0.43,  0.05, -0.31]
W_v (2, 4)  [-0.47,  0.44,  0.38, -0.50]
            [ 0.09, -0.08, -0.08, -0.23]
```

```
batch 0        q                k                v
  token 0 [-0.29, -0.73]   [-1.00,  0.51]   [ 0.13,  0.11]
  token 1 [-0.06,  1.10]   [-0.62,  0.43]   [ 0.85,  0.53]
  token 2 [ 0.20, -0.54]   [ 0.77,  0.10]   [ 0.13, -0.12]

batch 1        q                k                v
  token 0 [-0.03,  0.55]   [ 0.28, -0.34]   [ 0.31, -0.02]
  token 1 [ 0.22,  0.11]   [ 1.60, -0.38]   [ 0.86, -0.20]
  token 2 [-0.09,  0.74]   [-1.44,  0.93]   [ 0.36,  0.69]
```

```
scores = q @ k.T  (2, 3, 3)         weights = softmax(scores)  (2, 3, 3)

batch 0
  token 0 [-0.08, -0.13, -0.30]     [ 0.36,  0.34,  0.29]
  token 1 [ 0.63,  0.51,  0.06]     [ 0.41,  0.36,  0.23]
  token 2 [-0.47, -0.35,  0.10]     [ 0.26,  0.29,  0.45]

batch 1
  token 0 [-0.19, -0.25,  0.54]     [ 0.25,  0.23,  0.52]
  token 1 [ 0.03,  0.31, -0.21]     [ 0.32,  0.43,  0.25]
  token 2 [-0.27, -0.42,  0.82]     [ 0.21,  0.18,  0.61]
```

```
out_1 = weights @ v   (2, 3, 2)

batch 0                    batch 1
  token 0  [ 0.38,  0.19]    token 0  [ 0.47,  0.31]
  token 1  [ 0.39,  0.21]    token 1  [ 0.56,  0.08]
  token 2  [ 0.34,  0.13]    token 2  [ 0.44,  0.39]
```

## 4. Concat

```python
concat = torch.cat(head_outputs, dim=-1)
```

```
(2, 3, 2) + (2, 3, 2) -> (2, 3, 4)

             head 0          head 1
batch 0
  token 0 [ 0.03, -0.26,   0.38,  0.19]
  token 1 [ 0.18, -0.38,   0.39,  0.21]
  token 2 [ 0.14, -0.20,   0.34,  0.13]

batch 1
  token 0 [ 0.09,  0.04,   0.47,  0.31]
  token 1 [ 0.04,  0.02,   0.56,  0.08]
  token 2 [-0.51,  0.07,   0.44,  0.39]
```

## 5. Output projection: mix the heads

```python
out = self.proj(concat)   # concat @ W_o.T
```

```
(2, 3, 4) @ (4, 4) -> (2, 3, 4)

W_o (4, 4)  [ 0.19, -0.30,  0.18,  0.25]
            [ 0.36,  0.19, -0.49, -0.32]
            [ 0.25,  0.10, -0.39, -0.29]
            [ 0.47,  0.34, -0.22, -0.13]

batch 0
  token 0  [ 0.20, -0.28, -0.22, -0.18]
  token 1  [ 0.27, -0.27, -0.21, -0.16]
  token 2  [ 0.18, -0.19, -0.15, -0.09]

batch 1
  token 0  [ 0.17, -0.29, -0.24, -0.09]
  token 1  [ 0.12, -0.29, -0.23, -0.11]
  token 2  [ 0.06, -0.51, -0.40, -0.36]
```

```
out[1, 0, 0] = W_o row 0 · concat[1, 0]
             = (0.19)(0.09) + (-0.30)(0.04) + (0.18)(0.47) + (0.25)(0.31)
             ≈ 0.17
```
