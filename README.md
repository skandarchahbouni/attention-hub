# 10 - Multi-query attention (MQA)

`B` = batch, `T` = new tokens, `S` = past + new tokens, `C` = embedding dim, `N` = number of query heads, `H = C / N` = head size.
Here `B=2, T=3, C=4, N=2, H=2, context_size=3`.

```
x (B, T, C) -> q (B, N, T, H) -----------------------------\
            -> k, v (B, 1, T, H)  one head, shared by all ---> scores (B, N, T, S) -> out (B, N, T, H) -> (B, T, C)
```

Values are rounded to 2 decimals. `batch 1` is followed through each step.

## What changed from step 09

| | 09: multi-head | 10: multi-query |
|---|---|---|
| query heads | `N` | `N` |
| key / value heads | `N` | `1` |
| `W_q` | `(C, C)` | `(C, C)` |
| `W_k`, `W_v` | `(C, C)` each | `(H, C)` each |
| k, v | `(B, N, S, H)` | `(B, 1, S, H)` |
| KV cache size | `2 * B * N * S * H` | `2 * B * S * H` (`N` times smaller) |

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

## 1. Projections: N query heads, 1 key/value head

```python
q = self.split_heads(self.query(x))   # (B, N, T, H)
k = self.key(x).unsqueeze(1)          # (B, 1, T, H)
v = self.value(x).unsqueeze(1)        # (B, 1, T, H)
```

```
W_q (4, 4)                        W_k (2, 4)                        W_v (2, 4)
 head 0 [ 0.03, -0.26,  0.08, -0.47]   [ 0.09, -0.39, -0.35, -0.26]   [ 0.27, -0.06,  0.02,  0.12]
 head 0 [-0.36, -0.26,  0.32,  0.29]   [ 0.23,  0.20, -0.30,  0.15]   [ 0.31,  0.48, -0.39, -0.18]
 head 1 [-0.22, -0.02,  0.32,  0.50]
 head 1 [ 0.20,  0.07,  0.34, -0.29]
```

```
batch 1
             q head 0          q head 1           k (shared)        v (shared)
  token 0 [-0.18, -0.36]    [-0.15,  0.08]     [-0.24,  0.24]    [-0.03,  0.55]
  token 1 [-0.15, -0.01]    [ 0.44,  0.93]     [-1.11, -0.12]    [ 0.22,  0.11]
  token 2 [ 1.13, -1.06]    [-1.55,  0.49]     [ 1.11, -0.04]    [-0.09,  0.74]
```

## 2. Scores: every query head against the same keys

```python
scores = q @ k.transpose(-2, -1)
```

```
(2, 2, 3, 2) @ (2, 1, 2, 3) -> (2, 2, 3, 3)      the 1 is broadcast to N=2

                   after the causal mask                weights
batch 1, head 0   [-0.04,  -inf,  -inf]         [ 1.00,  0.00,  0.00]
                  [ 0.03,  0.17,  -inf]         [ 0.47,  0.53,  0.00]
                  [-0.53, -1.13,  1.30]         [ 0.13,  0.07,  0.80]

batch 1, head 1   [ 0.06,  -inf,  -inf]         [ 1.00,  0.00,  0.00]
                  [ 0.11, -0.60,  -inf]         [ 0.67,  0.33,  0.00]
                  [ 0.50,  1.66, -1.74]         [ 0.23,  0.74,  0.02]
```

```
weights[1, 1, 2] = [e^0.50, e^1.66, e^-1.74] / sum
                 = [1.65, 5.26, 0.18] / 7.08
                 ≈ [0.23, 0.74, 0.02]
```

The heads still differ, because each one has its own queries.

## 3. Weighted average of the shared values

```python
out = weights @ v
```

```
(2, 2, 3, 3) @ (2, 1, 3, 2) -> (2, 2, 3, 2)

batch 1        head 0             head 1
  token 0  [-0.03,  0.55]     [-0.03,  0.55]
  token 1  [ 0.11,  0.31]     [ 0.06,  0.40]
  token 2  [-0.06,  0.67]     [ 0.16,  0.23]
```

## 4. Concat and output projection

```
(2, 2, 3, 2) -> concat (2, 3, 4) -> @ W_o (4, 4) -> (2, 3, 4)

W_o (4, 4)  [ 0.20,  0.41,  0.44,  0.44]
            [ 0.10, -0.43,  0.05, -0.31]
            [-0.47,  0.44,  0.38, -0.50]
            [ 0.09, -0.08, -0.08, -0.23]

batch 1         head 0          head 1          after W_o
  token 0  [-0.03,  0.55,  -0.03,  0.55]   [ 0.45, -0.41, -0.03, -0.17]
  token 1  [ 0.11,  0.31,   0.06,  0.40]   [ 0.35, -0.25, -0.09, -0.11]
  token 2  [-0.06,  0.67,   0.16,  0.23]   [ 0.44, -0.36,  0.27, -0.13]
```

## 5. KV cache: one head only

```python
out, cache = attention(x[:, :2], causal=True)                   # prompt
out, cache = attention(x[:, 2:], causal=True, kv_cache=cache)   # new token
```

```
                      k and v shape
prompt                (2, 1, 2, 2)
new token             (2, 1, 1, 2)
cat on dim=2          (2, 1, 3, 2)        step 09 had (2, 2, 3, 2)
```

```
batch 1                   k                   v
  cached     t0  [-0.24,  0.24]      [-0.03,  0.55]
  cached     t1  [-1.11, -0.12]      [ 0.22,  0.11]
  new        t2  [ 1.11, -0.04]      [-0.09,  0.74]
```

> [!IMPORTANT]
> **The cache cannot grow past the context size.** It is never overwritten: when it is full, generation stops.
>
> ```python
> assert S <= self.context_size, f"context size exceeded: {S} > {self.context_size}"
> ```

The prompt + new token outputs are the same as the full pass in section 4.
