import torch
import torch.nn as nn


class SlidingWindowAttention(nn.Module):
    """Causal multi-head attention: each token sees only the last window_size tokens."""

    def __init__(self, embed_dim, num_heads, window_size):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.window_size = window_size     # W: tokens visible to a query, itself included
        self.head_size = embed_dim // num_heads
        # one (C, C) layer holds the projections of all the heads
        self.query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.key = nn.Linear(embed_dim, embed_dim, bias=False)
        self.value = nn.Linear(embed_dim, embed_dim, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)  # mixes the heads' outputs

    def split_heads(self, t):
        B, T, C = t.shape
        t = t.view(B, T, self.num_heads, self.head_size)  # (B, T, N, H)
        return t.transpose(1, 2)                          # (B, N, T, H)

    def forward(self, x, mask=None, kv_cache=None):
        # x: (B, T, C), with a cache: only the new tokens
        # mask: (B, all tokens so far) bool, True = real token, False = padding
        B, T, C = x.shape
        q = self.split_heads(self.query(x))      # (B, N, T, H)
        k = self.split_heads(self.key(x))        # (B, N, T, H)
        v = self.split_heads(self.value(x))      # (B, N, T, H)
        if kv_cache is not None:
            past_k, past_v = kv_cache            # (B, N, P, H) P = cached tokens, at most W - 1
            k = torch.cat([past_k, k], dim=2)    # (B, N, S, H) S = P + T
            v = torch.cat([past_v, v], dim=2)    # (B, N, S, H)
        S = k.size(2)                            # S = T without a cache
        scores = q @ k.transpose(-2, -1)         # (B, N, T, S) every head at once

        # sliding window: the query in row i sits in column P + i
        P = S - T
        ones = torch.ones(T, S, dtype=torch.bool, device=x.device)
        window = ones.tril(P).triu(P - self.window_size + 1)  # (T, S) itself + W - 1 before it
        if mask is not None:
            # no token may attend to padding, except to itself (an empty row would give nan)
            itself = ones.tril(P).triu(P)                     # (T, S)
            window = window & (mask[:, None, None, -S:] | itself)  # (B, 1, T, S)
        scores = scores.masked_fill(~window, float("-inf"))   # softmax turns -inf into 0
        weights = torch.softmax(scores, dim=-1)  # (B, N, T, S)
        out = weights @ v                        # (B, N, T, H)
        concat = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        out = self.proj(concat)                  # (B, T, C)
        # the next token only needs the last W - 1 keys and values
        start = max(S - (self.window_size - 1), 0)
        k, v = k[:, :, start:], v[:, :, start:]
        return out, (k, v)                       # pass (k, v) back in on the next call


if __name__ == "__main__":
    torch.manual_seed(0)      # same values as in the README
    x = torch.randn(2, 4, 4)  # (B, T, C)
    attention = SlidingWindowAttention(embed_dim=4, num_heads=2, window_size=3)
    # 1) process the prompt (first 3 tokens) and keep their keys and values
    out, cache = attention(x[:, :3])
    # 2) process only the new token, reusing the cache
    out, cache = attention(x[:, 3:], kv_cache=cache)
