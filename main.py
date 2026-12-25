import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    """Multi-head attention: all heads computed in parallel, no for loop."""

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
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

    def forward(self, x, causal=False, mask=None):
        # mask: (B, T) bool, True = real token, False = padding
        B, T, C = x.shape
        q = self.split_heads(self.query(x))      # (B, N, T, H)
        k = self.split_heads(self.key(x))        # (B, N, T, H)
        v = self.split_heads(self.value(x))      # (B, N, T, H)
        scores = q @ k.transpose(-2, -1)         # (B, N, T, T) every head at once
        if causal:
            # a token may only attend to itself and to earlier tokens
            causal_mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()  # (T, T)
            scores = scores.masked_fill(~causal_mask, float("-inf"))  # softmax turns -inf into 0
        if mask is not None:
            # no token may attend to a padding token
            key_mask = mask[:, None, None, :]    # (B, 1, 1, T)
            scores = scores.masked_fill(~key_mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # (B, N, T, T)
        out = weights @ v                        # (B, N, T, H)
        concat = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        return self.proj(concat)                 # (B, T, C)


if __name__ == "__main__":
    torch.manual_seed(0)      # same values as in the README
    x = torch.randn(2, 3, 4)  # (B, T, C)
    attention = MultiHeadAttention(embed_dim=4, num_heads=2)
    mask = torch.tensor([[True, True, True],
                         [True, True, False]])  # last token of batch 1 is padding
    out = attention(x, mask=mask)  # (B, T, C)
