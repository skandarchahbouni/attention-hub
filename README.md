# 09 - KV cache

`B` = batch, `T` = new tokens in this call, `P` = past (cached) tokens, `S = P + T`, `C` = embedding dim,
`N` = number of heads, `H = C / N` = head size.
Here `B=2, C=4, N=2, H=2, context_size=3`: 2 prompt tokens, then 1 new token.

```
new x (B, T, C) -> q (B, N, T, H) ------------------------------\
                -> k, v (B, N, T, H) -> append to cache (B, N, S, H) -> scores (B, N, T, S) -> (B, T, C)
```

When generating, past keys and values never change, so they are stored instead of recomputed.
Values are rounded to 2 decimals. `batch 1, head 0` is followed through each step.

## What changed from step 07

| | 07 | 09: KV cache |
|---|---|---|
| input `x` | whole sequence | new tokens only |
| k, v | recomputed every call | past ones reused, new ones appended |
| scores | `(B, N, T, T)` | `(B, N, T, S)` |
| causal mask | `tril()` | `tril(S - T)`, shape `(T, S)` |
| padding mask | `(B, T)` | `(B, S)` |
| returns | `out` | `out, (k, v)` |

## 0. Input

```
x (2, 3, 4)          tokens 0-1 = prompt, token 2 = new token

batch 0
  token 0  [-1.13, -1.15, -0.25, -0.43]
  token 1  [ 0.85,  0.69, -0.32, -2.12]
  token 2  [ 0.47, -0.16,  1.44,  0.27]

batch 1
  token 0  [ 0.17,  0.87, -0.14, -0.11]
  token 1  [ 0.93,  1.26,  2.00,  0.05]
  token 2  [ 0.62, -0.41, -0.84, -2.32]
```

## 1. Prefill: process the prompt

```python
out, cache = attention(x[:, :2], causal=True)
```

```
x (2, 2, 4) -> q, k, v (2, 2, 2, 2)        P=0, T=2, S=2

cache after this call: k, v (2, 2, 2, 2)

                          k                   v
batch 0, head 0   t0 [ 0.54, -0.48]    [-1.00,  0.51]
                  t1 [ 0.47,  0.11]    [-0.62,  0.43]
batch 0, head 1   t0 [-0.29, -0.73]    [ 0.13,  0.11]
                  t1 [-0.06,  1.10]    [ 0.85,  0.53]
batch 1, head 0   t0 [-0.24,  0.24]    [ 0.28, -0.34]
                  t1 [-1.11, -0.12]    [ 1.60, -0.38]
batch 1, head 1   t0 [-0.03,  0.55]    [ 0.31, -0.02]
                  t1 [ 0.22,  0.11]    [ 0.86, -0.20]
```

```
scores, batch 1, head 0         weights
  q0 [-0.04,  -inf]             [ 1.00,  0.00]
  q1 [ 0.03,  0.17]             [ 0.47,  0.53]
```

```
out (2, 2, 4)
batch 0
  token 0  [-0.29, -0.36, -0.28, -0.34]
  token 1  [-0.09, -0.69, -0.55, -0.45]
batch 1
  token 0  [ 0.21, -0.11, -0.08, -0.05]
  token 1  [ 0.37,  0.05,  0.02,  0.24]
```

## 2. New token: project only that token

```python
out, cache = attention(x[:, 2:], causal=True, kv_cache=cache)
```

```
x (2, 1, 4) -> q, k, v (2, 2, 1, 2)        P=2, T=1, S=3

                        q                  new k               new v
batch 0, head 0   [ 0.05,  0.40]      [-0.46, -0.31]      [ 0.77,  0.10]
batch 0, head 1   [ 0.49,  0.49]      [ 0.20, -0.54]      [ 0.13, -0.12]
batch 1, head 0   [ 1.13, -1.06]      [ 1.11, -0.04]      [-1.44,  0.93]
batch 1, head 1   [-1.55,  0.49]      [-0.09,  0.74]      [ 0.36,  0.69]
```

## 3. Append to the cache

```python
k = torch.cat([past_k, k], dim=2)   # same for v
```

```
(2, 2, 2, 2) + (2, 2, 1, 2) -> (2, 2, 3, 2)

batch 1, head 0           k                   v
  cached     t0  [-0.24,  0.24]      [ 0.28, -0.34]
  cached     t1  [-1.11, -0.12]      [ 1.60, -0.38]
  new        t2  [ 1.11, -0.04]      [-1.44,  0.93]
```

> [!IMPORTANT]
> **The cache cannot grow past the context size.** It is never overwritten: when it is full, generation stops.
>
> ```python
> assert S <= self.context_size, f"context size exceeded: {S} > {self.context_size}"
> ```

```
context_size = 3

prefill      [t0, t1, __]    S = 2  ok
new token    [t0, t1, t2]    S = 3  ok, cache is full
one more     [t0, t1, t2] t3 S = 4  AssertionError: context size exceeded: 4 > 3
```

## 4. Scores and weights: one row only

```
q (2, 2, 1, 2) @ k.T (2, 2, 2, 3) -> scores (2, 2, 1, 3)

mask = torch.ones(1, 3).tril(2) -> [ True, True, True]     the new token sees everything

                       scores                     weights
batch 0, head 0   [-0.17,  0.07, -0.15]     [ 0.31,  0.38,  0.31]
batch 0, head 1   [-0.50,  0.51, -0.16]     [ 0.19,  0.53,  0.27]
batch 1, head 0   [-0.53, -1.13,  1.30]     [ 0.13,  0.07,  0.80]
batch 1, head 1   [ 0.31, -0.29,  0.50]     [ 0.36,  0.20,  0.44]
```

```
weights[1, 0] = [e^-0.53, e^-1.13, e^1.30] / sum
              = [0.59, 0.32, 3.67] / 4.58
              = [0.13, 0.07, 0.80]
```

## 5. Output

```
weights @ v (2, 2, 1, 2) -> concat (2, 1, 4) -> @ W_o -> (2, 1, 4)

             head 0          head 1          after W_o
batch 0  [-0.30,  0.35,   0.51,  0.27]   [ 0.00, -0.38, -0.32, -0.17]
batch 1  [-1.00,  0.67,   0.44,  0.26]   [-0.25, -0.54, -0.43, -0.37]
```

```
head 0, batch 1:  0.13 * v0  +  0.07 * v1  +  0.80 * v2  ≈ [-1.00, 0.67]
```

## 6. Same result as without a cache

```
              full pass (causal)                prefill + new token
batch 0, t2   [ 0.00, -0.38, -0.32, -0.17]      [ 0.00, -0.38, -0.32, -0.17]
batch 1, t2   [-0.25, -0.54, -0.43, -0.37]      [-0.25, -0.54, -0.43, -0.37]
```
