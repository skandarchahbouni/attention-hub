import torch
import torch.nn as nn


class MultiHeadCrossAttention(nn.Module):
    """Multi-head cross-attention: target tokens attend to source tokens."""

    def __init__(self, embed_dim, source_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_size = embed_dim // num_heads
        # queries come from the target, keys and values from the source
        self.query = nn.Linear(embed_dim, embed_dim, bias=False)
        self.key = nn.Linear(source_dim, embed_dim, bias=False)    # C_src -> C
        self.value = nn.Linear(source_dim, embed_dim, bias=False)  # C_src -> C
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)  # mixes the heads' outputs

    def split_heads(self, t):
        B, L, C = t.shape                                 # L = T (target) or S (source)
        t = t.view(B, L, self.num_heads, self.head_size)  # (B, L, N, H)
        return t.transpose(1, 2)                          # (B, N, L, H)

    def forward(self, x, source):
        # x: (B, T, C) target, source: (B, S, C_src)
        B, T, C = x.shape
        q = self.split_heads(self.query(x))      # (B, N, T, H) from the target
        k = self.split_heads(self.key(source))   # (B, N, S, H) from the source
        v = self.split_heads(self.value(source)) # (B, N, S, H) from the source
        scores = q @ k.transpose(-2, -1)         # (B, N, T, S) each target vs each source token
        weights = torch.softmax(scores, dim=-1)  # (B, N, T, S)
        out = weights @ v                        # (B, N, T, H)
        concat = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        return self.proj(concat)                 # (B, T, C)


if __name__ == "__main__":
    torch.manual_seed(0)           # same values as in the README
    x = torch.randn(2, 3, 4)       # target (B, T, C)
    source = torch.randn(2, 4, 6)  # source (B, S, C_src)
    attention = MultiHeadCrossAttention(embed_dim=4, source_dim=6, num_heads=2)
    out = attention(x, source)     # (B, T, C)
