import torch
import torch.nn as nn


class SimpleSelfAttention(nn.Module):
    """Single-head self-attention with no projections: queries = keys = values = x."""

    def forward(self, x):
        # x: (B, T, C) = (batch, tokens, embedding dim)
        scores = x @ x.transpose(-2, -1)         # (B, T, T) similarity of every token pair
        weights = torch.softmax(scores, dim=-1)  # (B, T, T) each row sums to 1
        out = weights @ x                        # (B, T, C) weighted average of the tokens
        return out, scores, weights


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_printoptions(precision=2, sci_mode=False)

    x = torch.randn(2, 3, 4)  # 2 sentences, 3 tokens, 4 features per token
    out, scores, weights = SimpleSelfAttention()(x)

    for name, t in [("x", x), ("scores", scores), ("weights", weights), ("out", out)]:
        print(f"{name} {tuple(t.shape)}\n{t}\n")
