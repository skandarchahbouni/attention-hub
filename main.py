import torch
import torch.nn as nn


class GroupedQueryAttention(nn.Module):
    """Grouped-query attention: N query heads in G groups, one key/value head per group."""

    def __init__(self, embed_dim, num_heads, num_kv_heads, context_size):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        assert num_heads % num_kv_heads == 0, "num_heads must be divisible by num_kv_heads"
        self.num_heads = num_heads         # N
        self.num_kv_heads = num_kv_heads   # G
        self.context_size = context_size   # max tokens: past + new
        self.head_size = embed_dim // num_heads
        self.query = nn.Linear(embed_dim, embed_dim, bias=False)       # N query heads
        kv_dim = num_kv_heads * self.head_size
        self.key = nn.Linear(embed_dim, kv_dim, bias=False)            # G key heads
        self.value = nn.Linear(embed_dim, kv_dim, bias=False)          # G value heads
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)  # mixes the heads' outputs

    def split_heads(self, t, num_heads):
        B, T, _ = t.shape
        t = t.view(B, T, num_heads, self.head_size)       # (B, T, heads, H)
        return t.transpose(1, 2)                          # (B, heads, T, H)

    def forward(self, x, causal=False, mask=None, kv_cache=None):
        # x: (B, T, C), with a cache: only the new tokens
        # mask: (B, S) bool, True = real token, False = padding (S = past + new tokens)
        B, T, C = x.shape
        q = self.split_heads(self.query(x), self.num_heads)     # (B, N, T, H)
        k = self.split_heads(self.key(x), self.num_kv_heads)    # (B, G, T, H)
        v = self.split_heads(self.value(x), self.num_kv_heads)  # (B, G, T, H)
        if kv_cache is not None:
            past_k, past_v = kv_cache            # (B, G, P, H) P = past tokens
            k = torch.cat([past_k, k], dim=2)    # (B, G, S, H) S = P + T
            v = torch.cat([past_v, v], dim=2)    # (B, G, S, H)
        S = k.size(2)                            # S = T without a cache
        # *** CONTEXT LIMIT: the cache is never overwritten, a full cache means stop ***
        assert S <= self.context_size, f"context size exceeded: {S} > {self.context_size}"
        new_cache = (k, v)                       # cache the G heads, before repeating them
        # each key/value head serves N // G query heads in a row
        k = k.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)  # (B, N, S, H)
        v = v.repeat_interleave(self.num_heads // self.num_kv_heads, dim=1)  # (B, N, S, H)
        scores = q @ k.transpose(-2, -1)         # (B, N, T, S)
        if causal:
            # a token may only attend to itself and to earlier tokens
            # the diagonal is shifted by the P = S - T past tokens, which are all visible
            causal_mask = torch.ones(T, S, dtype=torch.bool, device=x.device).tril(S - T)  # (T, S)
            scores = scores.masked_fill(~causal_mask, float("-inf"))  # softmax turns -inf into 0
        if mask is not None:
            # no token may attend to a padding token
            key_mask = mask[:, None, None, :]    # (B, 1, 1, S)
            scores = scores.masked_fill(~key_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # (B, N, T, S)
        out = weights @ v                        # (B, N, T, H)
        concat = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        out = self.proj(concat)                  # (B, T, C)
        return out, new_cache                    # pass it back in on the next call


if __name__ == "__main__":
    torch.manual_seed(0)      # same values as in the README
    x = torch.randn(2, 3, 8)  # (B, T, C)
    attention = GroupedQueryAttention(embed_dim=8, num_heads=4, num_kv_heads=2, context_size=3)
    # 1) process the prompt (first 2 tokens) and keep their keys and values
    out, cache = attention(x[:, :2], causal=True)
    # 2) process only the new token, reusing the cache
    out, cache = attention(x[:, 2:], causal=True, kv_cache=cache)
