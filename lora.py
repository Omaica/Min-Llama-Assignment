import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    Low-Rank Adaptation wrapper for nn.Linear.
    Based on Hu et al. (ICLR 2022): https://arxiv.org/abs/2106.09685
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")

        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / float(r)
        self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        # Freeze pretrained base weights
        self.base_layer.weight.requires_grad = False
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad = False

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype

        # LoRA low-rank matrices A (r x in_features) and B (out_features x r)
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), device=device, dtype=dtype))
        self.reset_lora_parameters()

    def reset_lora_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        dropped_x = self.lora_dropout(x)
        lora_out = F.linear(F.linear(dropped_x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


def inject_lora(
    model: nn.Module,
    r: int = 8,
    lora_alpha: float = 16.0,
    lora_dropout: float = 0.05,
    target_modules: Tuple[str, ...] = (
        "compute_query",
        "compute_key",
        "compute_value",
        "compute_output",
    ),
) -> nn.Module:
    """
    Freeze all base model parameters and inject LoRALinear adapters into matching Linear modules.
    """
    for param in model.parameters():
        param.requires_grad = False

    for _, module in model.named_modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in target_modules:
                setattr(
                    module,
                    child_name,
                    LoRALinear(
                        base_layer=child,
                        r=r,
                        lora_alpha=lora_alpha,
                        lora_dropout=lora_dropout,
                    ),
                )
    return model


def count_parameters(model: nn.Module) -> Tuple[int, int, float]:
    """
    Return (trainable_params, total_params, trainable_percentage).
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    pct = 100.0 * trainable / max(total, 1)
    return trainable, total, pct
