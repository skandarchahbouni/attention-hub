# 01 - Single-head attention, no projection

`B` = batch, `T` = tokens, `C` = embedding dim. Here `B=2, T=3, C=4`.

```
x (B, T, C)  ->  scores (B, T, T)  ->  weights (B, T, T)  ->  out (B, T, C)
```

Each batch is computed independently. Values are rounded to 2 decimals.
`batch 1, token 0` is followed through each step.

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

## 1. Scores: dot product of every token pair

```python
scores = x @ x.transpose(-2, -1)
```

```
(2, 3, 4) @ (2, 4, 3) -> (2, 3, 3)

batch 0    tok 0  tok 1  tok 2
  token 0 [  2.85, -0.76, -0.82]
  token 1 [ -0.76,  5.77, -0.73]
  token 2 [ -0.82, -0.73,  2.40]

batch 1    tok 0  tok 1  tok 2
  token 0 [  0.83,  0.96,  0.12]
  token 1 [  0.96,  6.48, -1.75]
  token 2 [  0.12, -1.75,  6.62]
```

```
scores[1, 0, 1] = token 0 · token 1   (batch 1)
                = (0.17)(0.93) + (0.87)(1.26) + (-0.14)(2.00) + (-0.11)(0.05)
                ≈ 0.96
```

## 2. Weights: softmax on each row

```python
weights = torch.softmax(scores, dim=-1)
```

```
(2, 3, 3) -> (2, 3, 3)

batch 0    tok 0  tok 1  tok 2
  token 0 [  0.95,  0.03,  0.02]   sum = 1
  token 1 [  0.00,  1.00,  0.00]   sum = 1
  token 2 [  0.04,  0.04,  0.92]   sum = 1

batch 1    tok 0  tok 1  tok 2
  token 0 [  0.38,  0.43,  0.19]   sum = 1
  token 1 [  0.00,  1.00,  0.00]   sum = 1
  token 2 [  0.00,  0.00,  1.00]   sum = 1
```

```
weights[1, 0] = [e^0.83, e^0.96, e^0.12] / (e^0.83 + e^0.96 + e^0.12)
              = [2.29, 2.61, 1.13] / 6.03
              ≈ [0.38, 0.43, 0.19]
```

## 3. Output: weighted average of the tokens

```python
out = weights @ x
```

```
(2, 3, 3) @ (2, 3, 4) -> (2, 3, 4)

batch 0
  token 0  [-1.04, -1.08, -0.21, -0.46]
  token 1  [ 0.85,  0.69, -0.31, -2.11]
  token 2  [ 0.42, -0.16,  1.31,  0.14]

batch 1
  token 0  [ 0.58,  0.80,  0.66, -0.45]
  token 1  [ 0.93,  1.26,  2.00,  0.05]
  token 2  [ 0.62, -0.41, -0.84, -2.31]
```

```
out[1, 0] = 0.38 * token 0  +  0.43 * token 1  +  0.19 * token 2   (batch 1)
          ≈ [0.58, 0.80, 0.66, -0.45]
```
