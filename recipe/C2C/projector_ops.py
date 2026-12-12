"""Shared C2C projector math; callers retain native parameter names and RNG order."""
import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self, hidden, intermediate, dropout, dtype=None):
        super().__init__()
        self.norm = nn.RMSNorm(hidden, eps=1e-6, dtype=dtype)
        self.w1 = nn.Linear(hidden, intermediate, bias=False, dtype=dtype)
        self.w2 = nn.Linear(intermediate, hidden, bias=False, dtype=dtype)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.w2(torch.nn.functional.gelu(self.w1(self.norm(x)))))


def flatten(x):
    return x.transpose(1, 2).flatten(2)


def projection(hidden, network, batch, heads, tokens, dimension):
    return network(hidden).reshape(batch, tokens, heads, dimension).transpose(1, 2)


def modulation(hidden, network):
    return network(hidden).transpose(1, 2).unsqueeze(-1)


def gate(logit, temperature, uniform=None):
    if uniform is None:
        return (logit > 0).float()
    noise = -torch.log(-torch.log(uniform + 1e-20) + 1e-20)
    return ((logit + noise) / temperature).sigmoid()


def fuse(target, projected, scalar_logits, gate_value):
    return target + gate_value * scalar_logits.sigmoid() * projected
