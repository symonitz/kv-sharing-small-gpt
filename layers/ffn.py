"""Feed-forward layers: GPT-2's GELU MLP, and SwiGLU (the week-2 FFN and every MoE expert)."""
import torch.nn as nn


def silu(x):
    return x * nn.functional.sigmoid(x)


class MLP(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.dim = dim
        self.up = nn.Linear(dim, dim * 4, bias=True)
        self.down = nn.Linear(dim * 4, dim, bias=True)
        self.gelu = nn.GELU(approximate='tanh')
        # self.dropout = nn.Dropout(p=0.2)

        # three linear maps, no biases

    def forward(self, x): # x: [B, T, D]

        x1 = self.up(x)
        x1 = self.gelu(x1)
        x = self.down(x1)
        return x


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()

        self.dim = dim
        self.hidden = hidden
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)
        # self.dropout = nn.Dropout(p=0.2)

        # three linear maps, no biases

    def forward(self, x): # x: [B, T, D]

        x1 = self.gate(x)
        x1 = silu(x1)
        x2 = self.up(x)
        x_final = x1 * x2
        x = self.down(x_final)
        return x
        # return self.dropout(x)
