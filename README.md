# attention-hub

Attention mechanisms implemented step by step in PyTorch. Each step lives on its own branch with:

- `main.py`: the implementation, with a few comments
- `README.md`: the tensor operations of that step, shown with real values

This `main` branch is only the index.

## Branch tree

Each branch is **one commit** on top of its parent, so that commit is exactly what the step changes.

```
main
└── 01  single head, no projection
    └── 02  Q, K, V projections
        └── 03  multi-head, for loop
            └── 04  multi-head, vectorized
                ├── 05  cross-attention
                └── 06  causal
                    └── 07  padding mask
                        └── 09  KV cache
                            ├── 10  multi-query (MQA)
                            ├── 11  grouped-query (GQA)
                            ├── 12  latent attention (MLA)
                            └── 13  sliding window
```

`05`, `10`, `11`, `12` and `13` are side branches: independent variants that do not build on each other.
There is no `08`.

## The steps

| Step | Branch | Parent | What it adds | Changes |
|---|---|---|---|---|
| 01 | [01-single-head-attention-no-projection](../../tree/01-single-head-attention-no-projection) | `main` | `softmax(x @ x.T) @ x`, no learned weights | [b849868](../../commit/b849868) |
| 02 | [02-single-head-attention-qkv-projection](../../tree/02-single-head-attention-qkv-projection) | 01 | learned `W_q`, `W_k`, `W_v` | [3af96c8](../../commit/3af96c8) |
| 03 | [03-multi-head-attention-naive](../../tree/03-multi-head-attention-naive) | 02 | several heads in a for loop, concat, `W_o` | [776e6a0](../../commit/776e6a0) |
| 04 | [04-multi-head-attention-vectorized](../../tree/04-multi-head-attention-vectorized) | 03 | all heads in parallel with `view` and `transpose` | [86e730b](../../commit/86e730b) |
| 05 | [05-multi-head-cross-attention](../../tree/05-multi-head-cross-attention) | 04 | q from the target, k and v from a source of another size | [37b065e](../../commit/37b065e) |
| 06 | [06-causal-self-attention](../../tree/06-causal-self-attention) | 04 | `causal` argument: no attention to later tokens | [9e0518f](../../commit/9e0518f) |
| 07 | [07-masked-self-attention](../../tree/07-masked-self-attention) | 06 | `mask` argument for padding tokens | [2864412](../../commit/2864412) |
| 09 | [09-kv-cache](../../tree/09-kv-cache) | 07 | cache past k and v, context size limit | [0052385](../../commit/0052385) |
| 10 | [10-multi-query-attention](../../tree/10-multi-query-attention) | 09 | one k/v head shared by all query heads | [320f468](../../commit/320f468) |
| 11 | [11-grouped-query-attention](../../tree/11-grouped-query-attention) | 09 | one k/v head per group of query heads | [bd55f03](../../commit/bd55f03) |
| 12 | [12-multi-head-latent-attention](../../tree/12-multi-head-latent-attention) | 09 | cache a small latent, rebuild k and v from it | [4ae5009](../../commit/4ae5009) |
| 13 | [13-sliding-window-attention](../../tree/13-sliding-window-attention) | 09 | attend to the last `W` tokens only, fixed-size cache | [99d26fb](../../commit/99d26fb) |

## Seeing what changed

The branch shows the **result** of a step. The commit shows the **change**: removed lines in red, added lines in green.

**On GitHub**

- Click a hash in the "Changes" column to see that step alone.
- Start with `main.py`. The `README.md` diff is large, because it is mostly rewritten at each step.
- Compare a step with a later one on the same line with `compare/<older>...<newer>`, for example
  [04 to 07](../../compare/04-multi-head-attention-vectorized...07-masked-self-attention) (causal and padding together).
- Between two side branches, GitHub only shows what the second one changed since their common parent. Use `git diff` below for a direct comparison.

**In the terminal**

Fetch first; `origin/` names work without creating local branches.

```bash
git fetch

# one step
git show 3af96c8 -- main.py

# the main line, oldest first, one diff per step
git log --reverse -p origin/09-kv-cache -- main.py

# two variants side by side, here MQA and GQA
git diff origin/10-multi-query-attention origin/11-grouped-query-attention -- main.py

# the whole tree
git log --all --graph --oneline
```

A single `git log` follows one line of parents only, so it never shows all the side branches. Use `--all --graph` for that.

## Suggested reading order

1. `01` to `04`: how attention works and how it becomes multi-head
2. `06`, `07`, `09`: what is needed to generate text
3. `10`, `11`, `12`: three ways to shrink the KV cache
4. `05`, `13`: other variants

## Scope

These are teaching versions. None of them divides the scores by `sqrt(H)`, and there is no positional encoding or dropout.
