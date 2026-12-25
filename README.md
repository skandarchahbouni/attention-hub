# 11 - Grouped-query attention (GQA)

`B` = batch, `T` = new tokens, `S` = past + new tokens, `C` = embedding dim, `N` = number of query heads,
`G` = number of key/value heads, `H = C / N` = head size.
Here `B=2, T=3, C=8, N=4, G=2, H=2, context_size=3`.

```
x (B, T, C) -> q (B, N, T, H) ------------------------------------------------\
            -> k, v (B, G, T, H) -> cache -> repeat N/G times (B, N, S, H) ----> scores (B, N, T, S) -> (B, T, C)
```

Query heads are split into `G` groups. Each group shares one key/value head:

```
query head 0 --\
query head 1 ---> kv head 0
query head 2 --\
query head 3 ---> kv head 1
```

Values are rounded to 2 decimals. `batch 1` is followed through each step.

## What changed from MQA (step 10)

| | multi-head | 10: MQA | 11: GQA |
|---|---|---|---|
| key / value heads | `N` | `1` | `G` |
| `W_k`, `W_v` | `(C, C)` | `(H, C)` | `(G*H, C)` |
| k, v in the cache | `(B, N, S, H)` | `(B, 1, S, H)` | `(B, G, S, H)` |
| how heads get k, v | one each | broadcasting | `repeat_interleave` |

`G = 1` gives MQA, and `G = N` gives multi-head attention.

## 0. Input

```
x (2, 3, 8)

batch 0
  token 0  [-1.13, -1.15, -0.25, -0.43,  0.85,  0.69, -0.32, -2.12]
  token 1  [ 0.32, -1.26,  0.35,  0.31,  0.12,  1.24,  1.12, -0.25]
  token 2  [-1.35, -1.70,  0.57,  0.79,  0.60, -1.56, -0.34,  1.85]

batch 1
  token 0  [ 0.75, -0.59, -0.17,  0.18,  1.39,  1.59,  0.95, -0.84]
  token 1  [-0.61,  0.03, -0.49,  0.25,  0.44,  0.11,  0.64,  0.44]
  token 2  [-0.10,  0.79, -0.29,  0.05,  0.52,  2.30, -1.47, -1.59]
```

## 1. Projections: N query heads, G key/value heads

```python
q = self.split_heads(self.query(x), self.num_heads)     # (B, N, T, H)
k = self.split_heads(self.key(x), self.num_kv_heads)    # (B, G, T, H)
v = self.split_heads(self.value(x), self.num_kv_heads)  # (B, G, T, H)
```

```
W_q (8, 8)
  q head 0  [-0.16, -0.01,  0.23,  0.35,  0.14,  0.05,  0.24, -0.21]
  q head 0  [ 0.07, -0.27, -0.25, -0.18,  0.16,  0.14, -0.21,  0.11]
  q head 1  [ 0.19, -0.04,  0.01,  0.08,  0.22,  0.34, -0.27, -0.13]
  q head 1  [ 0.14,  0.29,  0.31,  0.31,  0.07, -0.31,  0.03, -0.22]
  q head 2  [-0.33,  0.31,  0.27, -0.35,  0.07, -0.06, -0.06, -0.16]
  q head 2  [ 0.14, -0.21,  0.13,  0.18,  0.25,  0.13, -0.35, -0.23]
  q head 3  [ 0.18,  0.07, -0.28, -0.20,  0.33,  0.24, -0.15, -0.09]
  q head 3  [-0.34, -0.01, -0.27, -0.27, -0.02,  0.05, -0.14,  0.21]

W_k (4, 8)
  kv head 0  [-0.22,  0.32,  0.24, -0.30, -0.09,  0.02,  0.05,  0.08]
  kv head 0  [ 0.14,  0.02, -0.17,  0.17, -0.34, -0.21, -0.09, -0.17]
  kv head 1  [-0.12, -0.29, -0.08,  0.08, -0.23, -0.02,  0.25, -0.04]
  kv head 1  [ 0.01, -0.03,  0.07,  0.22,  0.33,  0.22,  0.34, -0.03]

W_v (4, 8)
  kv head 0  [-0.32, -0.17,  0.24,  0.00, -0.18, -0.27, -0.33, -0.30]
  kv head 0  [-0.07,  0.19,  0.19, -0.34,  0.22, -0.28, -0.07, -0.14]
  kv head 1  [-0.07, -0.07, -0.32, -0.31, -0.06,  0.00, -0.16,  0.13]
  kv head 1  [-0.32, -0.02,  0.31, -0.14,  0.32,  0.13, -0.32,  0.22]
```

```
batch 1, q (4 heads)
           head 0            head 1            head 2            head 3
  token 0  [ 0.59,  0.38]    [ 0.88, -0.24]    [-0.46,  0.66]    [ 0.87, -0.51]
  token 1  [ 0.20,  0.03]    [-0.20, -0.23]    [-0.09, -0.31]    [ 0.01,  0.27]
  token 2  [ 0.12,  0.39]    [ 1.45, -0.22]    [ 0.43,  1.11]    [ 1.20,  0.08]

batch 1, k and v (2 heads)
           k head 0          k head 1          v head 0          v head 1
  token 0  [-0.56, -0.59]    [ 0.03,  1.21]    [-0.92, -0.35]    [-0.35, -0.15]
  token 1  [-0.02, -0.26]    [ 0.17,  0.39]    [-0.38, -0.17]    [ 0.05,  0.05]
  token 2  [-0.03, -0.20]    [-0.67,  0.21]    [ 0.07, -0.10]    [ 0.03,  0.49]
```

## 2. Repeat k, v for each group (new)

```python
k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)  # (B, N, S, H)
v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)
```

```
(2, 2, 3, 2) -> (2, 4, 3, 2)

heads before   [kv0, kv1]
heads after    [kv0, kv0, kv1, kv1]      one per query head
```

## 3. Scores and weights

```
(2, 4, 3, 2) @ (2, 4, 2, 3) -> (2, 4, 3, 3)

batch 1, after the causal mask                weights
query head 0 (kv head 0)
  q0  [-0.55,  -inf,  -inf]     [ 1.00,  0.00,  0.00]
  q1  [-0.13, -0.01,  -inf]     [ 0.47,  0.53,  0.00]
  q2  [-0.30, -0.10, -0.08]     [ 0.29,  0.35,  0.36]

query head 1 (kv head 0)
  q0  [-0.36,  -inf,  -inf]     [ 1.00,  0.00,  0.00]
  q1  [ 0.25,  0.06,  -inf]     [ 0.55,  0.45,  0.00]
  q2  [-0.69,  0.03,  0.00]     [ 0.20,  0.41,  0.40]

query head 2 (kv head 1)
  q0  [ 0.79,  -inf,  -inf]     [ 1.00,  0.00,  0.00]
  q1  [-0.38, -0.14,  -inf]     [ 0.44,  0.56,  0.00]
  q2  [ 1.35,  0.50, -0.06]     [ 0.60,  0.26,  0.15]

query head 3 (kv head 1)
  q0  [-0.60,  -inf,  -inf]     [ 1.00,  0.00,  0.00]
  q1  [ 0.32,  0.11,  -inf]     [ 0.55,  0.45,  0.00]
  q2  [ 0.13,  0.23, -0.78]     [ 0.40,  0.44,  0.16]
```

```
scores[1, 0, 1, 0] = q of head 0, token 1 · k of kv head 0, token 0
                   = (0.20)(-0.56) + (0.03)(-0.59)
                   = -0.13

weights[1, 0, 1] = [e^-0.13, e^-0.01, e^-inf] / sum
                 = [0.88, 0.99, 0] / 1.87
                 = [ 0.47,  0.53,  0.00]
```

## 4. Weighted average of the values

```python
out = weights @ v   # (2, 4, 3, 2)
```

```
batch 1
           head 0            head 1            head 2            head 3
  token 0  [-0.92, -0.35]    [-0.92, -0.35]    [-0.35, -0.15]    [-0.35, -0.15]
  token 1  [-0.63, -0.25]    [-0.67, -0.27]    [-0.12, -0.04]    [-0.17, -0.06]
  token 2  [-0.37, -0.20]    [-0.31, -0.18]    [-0.19,  0.00]    [-0.11,  0.04]
```

## 5. Concat and output projection

```
(2, 4, 3, 2) -> concat (2, 3, 8) -> @ W_o (8, 8) -> (2, 3, 8)

concat, batch 1     head 0         head 1         head 2         head 3
  token 0  [-0.92, -0.35] | [-0.92, -0.35] | [-0.35, -0.15] | [-0.35, -0.15]
  token 1  [-0.63, -0.25] | [-0.67, -0.27] | [-0.12, -0.04] | [-0.17, -0.06]
  token 2  [-0.37, -0.20] | [-0.31, -0.18] | [-0.19,  0.00] | [-0.11,  0.04]

W_o (8, 8)
      0  [-0.04, -0.16,  0.28, -0.29,  0.04, -0.07,  0.25,  0.10]
      0  [ 0.17,  0.12, -0.09, -0.07, -0.29,  0.19,  0.28,  0.24]
      0  [-0.25,  0.02, -0.25, -0.19, -0.21,  0.12, -0.21, -0.01]
      0  [ 0.01,  0.23, -0.27, -0.24, -0.21,  0.25, -0.13,  0.30]
      0  [ 0.13,  0.04,  0.00, -0.07,  0.04, -0.08,  0.00,  0.05]
      0  [-0.28, -0.19,  0.29, -0.29, -0.03,  0.35,  0.13,  0.01]
      0  [-0.31,  0.18, -0.25, -0.10, -0.12, -0.05,  0.00,  0.29]
      0  [ 0.04,  0.32,  0.22, -0.22,  0.16, -0.25, -0.15,  0.10]

out, batch 1
  token 0  [-0.17, -0.16,  0.65,  0.27, -0.12,  0.07,  0.49, -0.25]
  token 1  [-0.10, -0.09,  0.43,  0.20, -0.08,  0.08,  0.34, -0.19]
  token 2  [-0.02, -0.01,  0.26,  0.14, -0.05,  0.09,  0.21, -0.11]

out, batch 0
  token 0  [ 0.13,  0.24, -0.49, -0.06,  0.10,  0.01, -0.40,  0.21]
  token 1  [ 0.11,  0.06, -0.02,  0.04,  0.03,  0.10, -0.10,  0.03]
  token 2  [ 0.14,  0.19, -0.08,  0.14,  0.04,  0.20, -0.13,  0.02]
```

## 6. KV cache: G heads

The cache is saved **before** the repeat, so it stays small.

```
                      k and v shape
prompt                (2, 2, 2, 2)
new token             (2, 2, 1, 2)
cat on dim=2          (2, 2, 3, 2)        MQA: (2, 1, 3, 2)     multi-head: (2, 4, 3, 2)
```

> [!IMPORTANT]
> **The cache cannot grow past the context size.** It is never overwritten: when it is full, generation stops.
>
> ```python
> assert S <= self.context_size, f"context size exceeded: {S} > {self.context_size}"
> ```
