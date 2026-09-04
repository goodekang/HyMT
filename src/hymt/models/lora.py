"""Rank-8 LoRA on query and value projections (Hu et al., 2022)."""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int = 8, alpha: float = 8.0) -> None:
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"LoRALinear wraps nn.Linear, got {type(linear)}")
        self.linear = linear
        for param in self.linear.parameters():
            param.requires_grad = False
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.zeros(rank, linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scaling


_Q_NAMES = {"q_proj", "query"}
_V_NAMES = {"v_proj", "value"}


def inject_lora_qv(module: nn.Module, rank: int = 8, alpha: float = 8.0) -> int:
    """Wrap CLIP ``q_proj``/``v_proj`` or DINOv2 ``query``/``value`` with LoRA."""
    if rank <= 0:
        return 0
    n = 0
    for name, child in list(module.named_children()):
        if name in _Q_NAMES | _V_NAMES and isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha))
            n += 1
        else:
            n += inject_lora_qv(child, rank=rank, alpha=alpha)
    return n


def freeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


def lora_parameter_count(module: nn.Module) -> int:
    return sum(p.numel() for n, p in module.named_parameters() if "lora_" in n)


def trainable_parameter_count(module: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total


def iter_lora_params(module: nn.Module) -> Iterable[nn.Parameter]:
    for name, param in module.named_parameters():
        if param.requires_grad and "lora_" in name:
            yield param
