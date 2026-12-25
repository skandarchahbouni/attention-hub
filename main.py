import torch
import torch.nn as nn


class MultiHeadLatentAttention(nn.Module):
    """Multi-head latent attention: keys and values are rebuilt from a small cached latent."""

    def __init__(self, embed_dim, num_heads, latent_dim, context_size):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.context_size = context_size   # max tokens: past + new
        self.head_size = embed_dim // num_heads
        self.query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.kv_down = nn.Linear(embed_dim, latent_dim, bias=False)  # C -> L, compress
        self.key_up = nn.Linear(latent_dim, embed_dim, bias=False)   # L -> C, rebuild keys
        self.value_up = nn.Linear(latent_dim, embed_dim, bias=False) # L -> C, rebuild values
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)  # mixes the heads' outputs

    def split_heads(self, t):
        B, T, C = t.shape                                 # T can be T or S here
        t = t.view(B, T, self.num_heads, self.head_size)  # (B, T, N, H)
        return t.transpose(1, 2)                          # (B, N, T, H)

    def forward(self, x, causal=False, mask=None, latent_cache=None):
        # x: (B, T, C), with a cache: only the new tokens
        # mask: (B, S) bool, True = real token, False = padding (S = past + new tokens)
        B, T, C = x.shape
        q = self.split_heads(self.query(x))      # (B, N, T, H)
        latent = self.kv_down(x)                 # (B, T, L) one small vector per token
        if latent_cache is not None:
            latent = torch.cat([latent_cache, latent], dim=1)  # (B, S, L) S = P + T
        S = latent.size(1)                       # S = T without a cache
        # *** CONTEXT LIMIT: the cache is never overwritten, a full cache means stop ***
        assert S <= self.context_size, f"context size exceeded: {S} > {self.context_size}"
        k = self.split_heads(self.key_up(latent))    # (B, N, S, H) rebuilt on every call
        v = self.split_heads(self.value_up(latent))  # (B, N, S, H)
        scores = q @ k.transpose(-2, -1)         # (B, N, T, S) every head at once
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
        return out, latent                       # only the latent is cached


if __name__ == "__main__":
    torch.manual_seed(0)      # same values as in the README
    x = torch.randn(2, 3, 8)  # (B, T, C)
    attention = MultiHeadLatentAttention(embed_dim=8, num_heads=4, latent_dim=2, context_size=3)
    # 1) process the prompt (first 2 tokens) and keep their latents
    out, cache = attention(x[:, :2], causal=True)
    # 2) process only the new token, reusing the cache
    out, cache = attention(x[:, 2:], causal=True, latent_cache=cache)
