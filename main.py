import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    """Single-head self-attention with learned query, key and value projections."""

    def __init__(self, embed_dim, head_size):
        super().__init__()
        self.query = nn.Linear(embed_dim, head_size, bias=False)  # what a token looks for
        self.key = nn.Linear(embed_dim, head_size, bias=False)    # what a token is matched on
        self.value = nn.Linear(embed_dim, head_size, bias=False)  # what a token passes on

    def forward(self, x):
        # x: (B, T, C) = (batch, tokens, embedding dim)
        q = self.query(x)                        # (B, T, H) H = head size
        k = self.key(x)                          # (B, T, H)
        v = self.value(x)                        # (B, T, H)
        scores = q @ k.transpose(-2, -1)         # (B, T, T) match of every query with every key
        weights = torch.softmax(scores, dim=-1)  # (B, T, T) each row sums to 1
        out = weights @ v                        # (B, T, H) weighted average of the values
        return out


class MultiHeadAttention(nn.Module):
    """Naive multi-head attention: run the heads one by one in a for loop."""

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        head_size = embed_dim // num_heads
        self.heads = nn.ModuleList([SelfAttention(embed_dim, head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)  # mixes the heads' outputs

    def forward(self, x):
        # x: (B, T, C)
        head_outputs = []
        for head in self.heads:
            head_outputs.append(head(x))         # (B, T, H) H = C // num_heads
        concat = torch.cat(head_outputs, dim=-1) # (B, T, C) heads side by side
        out = self.proj(concat)                  # (B, T, C)
        return out


if __name__ == "__main__":
    torch.manual_seed(0)      # same values as in the README
    x = torch.randn(2, 3, 4)  # (B, T, C)
    attention = MultiHeadAttention(embed_dim=4, num_heads=2)
    out = attention(x)        # (B, T, C)
