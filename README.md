# 12 - Multi-head latent attention (MLA)

`B` = batch, `T` = new tokens, `S` = past + new tokens, `C` = embedding dim, `N` = number of heads, `H = C / N` = head size,
`L` = latent dim.
Here `B=2, T=3, C=8, N=4, H=2, L=2, context_size=3`.

```
x (B, T, C) --> q (B, N, T, H) -------------------------------------------------------------\
            \-> kv_down -> latent (B, T, L) -> cache (B, S, L) -> key_up   -> k (B, N, S, H) --> scores -> (B, T, C)
                                                              \-> value_up -> v (B, N, S, H) --/
```

Each token is compressed to `L` numbers. Only those are cached, and `k`, `v` are rebuilt from them.
Values are rounded to 2 decimals. `batch 1` is followed through each step.

This is the latent compression part of MLA. It leaves out two things DeepSeek's version has:
the separate positional (RoPE) part of q and k, and the optional compression of q.

## What changed from multi-head (step 09)

| | 09: multi-head | 12: MLA |
|---|---|---|
| k, v | `x @ W_k.T`, `x @ W_v.T` | `latent @ W_up.T` |
| new layers | | `kv_down (C -> L)`, `key_up`, `value_up (L -> C)` |
| cached | `k` and `v` | `latent` |
| cache shape | 2 x `(B, N, S, H)` | `(B, S, L)` |
| numbers per token (here) | `2 * N * H = 16` | `L = 2` |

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

## 1. Queries (unchanged)

```python
q = self.split_heads(self.query(x))   # (B, N, T, H)
```

```
W_q (8, 8)
  head 0  [-0.16, -0.01,  0.23,  0.35,  0.14,  0.05,  0.24, -0.21]
  head 0  [ 0.07, -0.27, -0.25, -0.18,  0.16,  0.14, -0.21,  0.11]
  head 1  [ 0.19, -0.04,  0.01,  0.08,  0.22,  0.34, -0.27, -0.13]
  head 1  [ 0.14,  0.29,  0.31,  0.31,  0.07, -0.31,  0.03, -0.22]
  head 2  [-0.33,  0.31,  0.27, -0.35,  0.07, -0.06, -0.06, -0.16]
  head 2  [ 0.14, -0.21,  0.13,  0.18,  0.25,  0.13, -0.35, -0.23]
  head 3  [ 0.18,  0.07, -0.28, -0.20,  0.33,  0.24, -0.15, -0.09]
  head 3  [-0.34, -0.01, -0.27, -0.27, -0.02,  0.05, -0.14,  0.21]

batch 1, q
           head 0            head 1            head 2            head 3
  token 0  [ 0.59,  0.38]    [ 0.88, -0.24]    [-0.46,  0.66]    [ 0.87, -0.51]
  token 1  [ 0.20,  0.03]    [-0.20, -0.23]    [-0.09, -0.31]    [ 0.01,  0.27]
  token 2  [ 0.12,  0.39]    [ 1.45, -0.22]    [ 0.43,  1.11]    [ 1.20,  0.08]
```

## 2. Compress to the latent (new)

```python
latent = self.kv_down(x)   # (B, T, L)
```

```
(2, 3, 8) @ (8, 2) -> (2, 3, 2)

W_down (2, 8)
  [-0.22,  0.32,  0.24, -0.30, -0.09,  0.02,  0.05,  0.08]
  [ 0.14,  0.02, -0.17,  0.17, -0.34, -0.21, -0.09, -0.17]

latent, batch 0
  token 0  [-0.32, -0.25]
  token 1  [-0.44, -0.35]
  token 2  [-0.29, -0.35]

latent, batch 1
  token 0  [-0.56, -0.59]
  token 1  [-0.02, -0.26]
  token 2  [-0.03, -0.20]
```

## 3. Rebuild k and v from the latent (new)

```python
k = self.split_heads(self.key_up(latent))    # (B, N, S, H)
v = self.split_heads(self.value_up(latent))  # (B, N, S, H)
```

```
(2, 3, 2) @ (2, 8) -> (2, 3, 8) -> split (2, 4, 3, 2)

W_key_up (8, 2)
  head 0  [-0.25, -0.58]
  head 0  [-0.15,  0.15]
  head 1  [-0.46, -0.04]
  head 1  [ 0.51, -0.07]
  head 2  [ 0.02, -0.06]
  head 2  [ 0.14,  0.45]
  head 3  [ 0.67,  0.45]
  head 3  [ 0.67, -0.05]

W_value_up (8, 2)
  head 0  [-0.64, -0.34]
  head 0  [ 0.48,  0.00]
  head 1  [-0.35, -0.54]
  head 1  [-0.66, -0.60]
  head 2  [-0.14,  0.39]
  head 2  [ 0.38, -0.68]
  head 3  [ 0.44, -0.55]
  head 3  [-0.15, -0.29]

batch 1, k
           head 0            head 1            head 2            head 3
  token 0  [ 0.48,  0.00]    [ 0.28, -0.24]    [ 0.02, -0.35]    [-0.64, -0.35]
  token 1  [ 0.16, -0.04]    [ 0.02,  0.01]    [ 0.02, -0.12]    [-0.13,  0.00]
  token 2  [ 0.12, -0.03]    [ 0.02,  0.00]    [ 0.01, -0.09]    [-0.11, -0.01]

batch 1, v
           head 0            head 1            head 2            head 3
  token 0  [ 0.56, -0.27]    [ 0.52,  0.73]    [-0.15,  0.19]    [ 0.08,  0.25]
  token 1  [ 0.10, -0.01]    [ 0.15,  0.17]    [-0.10,  0.17]    [ 0.14,  0.08]
  token 2  [ 0.08, -0.01]    [ 0.12,  0.13]    [-0.07,  0.12]    [ 0.10,  0.06]
```

```
k[1, 0, 0, 0] = latent[1, 0] . W_key_up row 0
              = (-0.56)(-0.25) + (-0.59)(-0.58)
              = 0.48
```

All 4 heads are built from the same 2 numbers, so each of `k` and `v` has rank at most `L`.

## 4. Scores and weights

```
(2, 4, 3, 2) @ (2, 4, 2, 3) -> (2, 4, 3, 3)

batch 1, after the causal mask                weights
head 0
  q0  [ 0.28,  -inf,  -inf]     [ 1.00,  0.00,  0.00]
  q1  [ 0.10,  0.03,  -inf]     [ 0.52,  0.48,  0.00]
  q2  [ 0.06,  0.01,  0.01]     [ 0.35,  0.33,  0.33]

head 1
  q0  [ 0.30,  -inf,  -inf]     [ 1.00,  0.00,  0.00]
  q1  [ 0.00, -0.01,  -inf]     [ 0.50,  0.50,  0.00]
  q2  [ 0.46,  0.02,  0.03]     [ 0.44,  0.28,  0.28]

head 2
  q0  [-0.24,  -inf,  -inf]     [ 1.00,  0.00,  0.00]
  q1  [ 0.10,  0.04,  -inf]     [ 0.52,  0.48,  0.00]
  q2  [-0.37, -0.13, -0.10]     [ 0.28,  0.36,  0.37]

head 3
  q0  [-0.38,  -inf,  -inf]     [ 1.00,  0.00,  0.00]
  q1  [-0.10,  0.00,  -inf]     [ 0.47,  0.53,  0.00]
  q2  [-0.80, -0.16, -0.13]     [ 0.21,  0.39,  0.40]
```

```
weights[1, 0, 1] = [e^0.10, e^0.03, e^-inf] / sum
                 = [1.10, 1.03, 0] / 2.13
                 = [ 0.52,  0.48,  0.00]
```

## 5. Weighted average, concat, output projection

```
out = weights @ v   (2, 4, 3, 2)

batch 1
           head 0            head 1            head 2            head 3
  token 0  [ 0.56, -0.27]    [ 0.52,  0.73]    [-0.15,  0.19]    [ 0.08,  0.25]
  token 1  [ 0.34, -0.14]    [ 0.33,  0.45]    [-0.12,  0.18]    [ 0.11,  0.16]
  token 2  [ 0.25, -0.10]    [ 0.30,  0.40]    [-0.10,  0.16]    [ 0.11,  0.11]
```

```
(2, 4, 3, 2) -> concat (2, 3, 8) -> @ W_o (8, 8) -> (2, 3, 8)

W_o (8, 8)
  [-0.07, -0.07, -0.32, -0.31, -0.06,  0.00, -0.16,  0.13]
  [-0.32, -0.02,  0.31, -0.14,  0.32,  0.13, -0.32,  0.22]
  [-0.04, -0.16,  0.28, -0.29,  0.04, -0.07,  0.25,  0.10]
  [ 0.17,  0.12, -0.09, -0.07, -0.29,  0.19,  0.28,  0.24]
  [-0.25,  0.02, -0.25, -0.19, -0.21,  0.12, -0.21, -0.01]
  [ 0.01,  0.23, -0.27, -0.24, -0.21,  0.25, -0.13,  0.30]
  [ 0.13,  0.04,  0.00, -0.07,  0.04, -0.08,  0.00,  0.05]
  [-0.28, -0.19,  0.29, -0.29, -0.03,  0.35,  0.13,  0.01]

out, batch 0
  token 0  [-0.18, -0.05, -0.01,  0.04, -0.19, -0.12,  0.00, -0.06]
  token 1  [-0.21, -0.05, -0.02,  0.04, -0.23, -0.15,  0.00, -0.08]
  token 2  [-0.21, -0.06, -0.01,  0.06, -0.22, -0.14,  0.00, -0.06]

out, batch 1
  token 0  [-0.37, -0.11, -0.02,  0.12, -0.38, -0.23,  0.00, -0.08]
  token 1  [-0.24, -0.08,  0.00,  0.12, -0.23, -0.12, -0.01, -0.02]
  token 2  [-0.23, -0.07,  0.00,  0.09, -0.20, -0.12, -0.01, -0.01]
```

## 6. Latent cache

```python
out, cache = attention(x[:, :2], causal=True)                       # prompt
out, cache = attention(x[:, 2:], causal=True, latent_cache=cache)   # new token
```

```
                      cache shape
prompt                (2, 2, 2)
new token             (2, 1, 2)
cat on dim=1          (2, 3, 2)        multi-head: k and v of (2, 4, 3, 2) each

batch 1
  cached     t0  [-0.56, -0.59]
  cached     t1  [-0.02, -0.26]
  new        t2  [-0.03, -0.20]
```

The trade-off: less memory, but `k` and `v` are recomputed from the whole cache at every step.

> [!IMPORTANT]
> **The cache cannot grow past the context size.** It is never overwritten: when it is full, generation stops.
>
> ```python
> assert S <= self.context_size, f"context size exceeded: {S} > {self.context_size}"
> ```

The prompt + new token outputs are the same as the full pass in section 5.
