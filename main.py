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


if __name__ == "__main__":
    x = torch.randn(2, 3, 4)  # (B, T, C)
    attention = SelfAttention(embed_dim=4, head_size=2)
    out = attention(x)        # (B, T, H)
