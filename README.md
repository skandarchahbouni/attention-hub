# 13 - Sliding window attention

`B` = batch, `T` = new tokens, `P` = cached tokens, `S = P + T`, `C` = embedding dim, `N` = number of heads,
`H = C / N` = head size, `W` = window size.
Here `B=2, T=4, C=4, N=2, H=2, W=3`.

A token attends to itself and to the `W - 1` tokens before it. It is always causal.

```
x (B, T, C) -> q, k, v -> scores (B, N, T, S) -> WINDOW MASK -> softmax -> out (B, T, C)
                  \-> keep only the last W - 1 keys and values in the cache
```

Values are rounded to 2 decimals. `batch 1` is followed through each step.

## What changed from step 09

| | 09: KV cache | 13: sliding window |
|---|---|---|
| visible to token `t` | `0 .. t` | `t-W+1 .. t` |
| call | `forward(x, causal, mask, kv_cache)` | `forward(x, mask, kv_cache)` |
| mask | `tril` | `tril` and `triu` |
| cache size | grows to `context_size` | at most `W - 1` tokens |
| cache full | stop | drop the oldest token |

## 0. Input

```
x (2, 4, 4)

batch 0
  token 0  [-1.13, -1.15, -0.25, -0.43]
  token 1  [ 0.85,  0.69, -0.32, -2.12]
  token 2  [ 0.32, -1.26,  0.35,  0.31]
  token 3  [ 0.12,  1.24,  1.12, -0.25]

batch 1
  token 0  [-1.35, -1.70,  0.57,  0.79]
  token 1  [ 0.60, -1.56, -0.34,  1.85]
  token 2  [ 0.75, -0.59, -0.17,  0.18]
  token 3  [ 1.39,  1.59,  0.95, -0.84]
```

## 1. q, k, v (unchanged)

```
W_q (4, 4)
  head 0  [-0.32, -0.23, -0.35, -0.47]
  head 0  [-0.29,  0.43,  0.22,  0.24]
  head 1  [ 0.03, -0.26,  0.08, -0.47]
  head 1  [-0.36, -0.26,  0.32,  0.29]

W_k (4, 4)
  head 0  [-0.22, -0.02,  0.32,  0.50]
  head 0  [ 0.20,  0.07,  0.34, -0.29]
  head 1  [ 0.09, -0.39, -0.35, -0.26]
  head 1  [ 0.23,  0.20, -0.30,  0.15]

W_v (4, 4)
  head 0  [ 0.27, -0.06,  0.02,  0.12]
  head 0  [ 0.31,  0.48, -0.39, -0.18]
  head 1  [ 0.20,  0.41,  0.44,  0.44]
  head 1  [ 0.10, -0.43,  0.05, -0.31]

batch 1, q
           head 0            head 1
  token 0  [ 0.26, -0.02]    [ 0.08,  1.34]
  token 1  [-0.58, -0.47]    [-0.48,  0.62]
  token 2  [-0.13, -0.46]    [ 0.07, -0.12]
  token 3  [-0.75,  0.28]    [ 0.10, -0.86]

batch 1, k
           head 0            head 1
  token 0  [ 0.91, -0.43]    [ 0.13, -0.70]
  token 1  [ 0.71, -0.65]    [ 0.30,  0.20]
  token 2  [-0.12,  0.00]    [ 0.31,  0.13]
  token 3  [-0.45,  0.95]    [-0.60,  0.23]

batch 1, v
           head 0            head 1
  token 0  [-0.16, -1.60]    [-0.37,  0.38]
  token 1  [ 0.47, -0.77]    [ 0.14,  0.14]
  token 2  [ 0.26, -0.02]    [-0.09,  0.26]
  token 3  [ 0.20,  0.98]    [ 0.97, -0.24]
```

## 2. The window mask (new)

```python
P = S - T
ones = torch.ones(T, S, dtype=torch.bool, device=x.device)
window = ones.tril(P).triu(P - self.window_size + 1)
```

```
tril(0): no future tokens      triu(-2): nothing older than 2 tokens back

          k0     k1     k2     k3
  q0  [ True, False, False, False]
  q1  [ True,  True, False, False]
  q2  [ True,  True,  True, False]
  q3  [False,  True,  True,  True]
                                       q3 no longer sees token 0
```

## 3. Scores and weights

```
(2, 2, 4, 2) @ (2, 2, 2, 4) -> (2, 2, 4, 4)

batch 1, masked scores                      weights
head 0
  q0  [ 0.24,  -inf,  -inf,  -inf]    [ 1.00,  0.00,  0.00,  0.00]
  q1  [-0.33, -0.11,  -inf,  -inf]    [ 0.45,  0.55,  0.00,  0.00]
  q2  [ 0.08,  0.21,  0.02,  -inf]    [ 0.32,  0.37,  0.31,  0.00]
  q3  [ -inf, -0.71,  0.09,  0.61]    [ 0.00,  0.14,  0.32,  0.54]

head 1
  q0  [-0.92,  -inf,  -inf,  -inf]    [ 1.00,  0.00,  0.00,  0.00]
  q1  [-0.49, -0.02,  -inf,  -inf]    [ 0.38,  0.62,  0.00,  0.00]
  q2  [ 0.09,  0.00,  0.01,  -inf]    [ 0.35,  0.32,  0.32,  0.00]
  q3  [ -inf, -0.14, -0.08, -0.26]    [ 0.00,  0.34,  0.36,  0.30]
```

```
weights[1, 0, 3] = [0, e^-0.71, e^0.09, e^0.61] / sum
                 = [0, 0.49, 1.09, 1.84] / 3.42
                 = [ 0.00,  0.14,  0.32,  0.54]
```

## 4. Output

```
out = weights @ v  ->  concat  ->  @ W_o

W_o (4, 4)
  [-0.47,  0.44,  0.38, -0.50]
  [ 0.09, -0.08, -0.08, -0.23]
  [ 0.19, -0.30,  0.18,  0.25]
  [ 0.36,  0.19, -0.49, -0.32]

             sliding window (W=3)                full causal (step 09)
batch 0
  token 0  [-0.82,  0.00,  0.11,  0.09]     [-0.82,  0.00,  0.11,  0.09]
  token 1  [-0.63, -0.03,  0.02,  0.12]     [-0.63, -0.03,  0.02,  0.12]
  token 2  [-0.53, -0.05,  0.07,  0.07]     [-0.53, -0.05,  0.07,  0.07]
  token 3  [ 0.25, -0.10, -0.14,  0.02]     [ 0.04, -0.09, -0.12,  0.08]
batch 1
  token 0  [-0.97,  0.06,  0.47, -0.30]     [-0.97,  0.06,  0.47, -0.30]
  token 1  [-0.73,  0.06,  0.42, -0.19]     [-0.73,  0.06,  0.42, -0.19]
  token 2  [-0.63,  0.04,  0.32, -0.11]     [-0.63,  0.04,  0.32, -0.11]
  token 3  [ 0.15, -0.05,  0.00, -0.01]     [-0.11, -0.04,  0.04,  0.03]
```

Tokens 0 to 2 are identical, because their whole history fits in the window. Only token 3 differs.

## 5. Cache with a fixed size

```python
start = max(S - (self.window_size - 1), 0)
k, v = k[:, :, start:], v[:, :, start:]
```

```python
out, cache = attention(x[:, :3])                    # prompt
out, cache = attention(x[:, 3:], kv_cache=cache)    # new token
```

```
                  used in scores      kept in cache (W - 1 = 2)
prompt            [t0, t1, t2]        [t1, t2]        t0 dropped
new token         [t1, t2, t3]        [t2, t3]        t1 dropped

cache shape of k, v: (2, 2, 2, 2) after every call
```

```
batch 1, head 0       k after prompt          k after new token
                  t1  [ 0.71, -0.65]        t2  [-0.12,  0.00]
                  t2  [-0.12,  0.00]        t3  [-0.45,  0.95]
```

> [!IMPORTANT]
> **The cache no longer grows.** Old tokens are dropped, so there is no context size assertion in this attention layer.

With a padding `mask`, pass one entry per token seen so far; the layer keeps the last `S`.
A padding token can always attend to itself, so no row is ever fully masked (which would give `nan`).
