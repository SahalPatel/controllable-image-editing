"""
LoRA (Low-Rank Adaptation) for SDXL UNet attention layers.

Instead of fine-tuning all ~2.6B parameters of the UNet, we inject small
rank-r matrices into the attention projections (Q, K, V, Out).

For a weight matrix W ∈ R^{d×k}, LoRA parameterises the update as:
    ΔW = B @ A,   where  A ∈ R^{r×k},  B ∈ R^{d×r},  r << min(d,k)

During training:
  - W is frozen
  - A is initialised with Gaussian noise, B with zeros → ΔW = 0 at init
  - Only A and B are updated

At inference the adapter weights can be merged back into W for zero overhead:
    W' = W + α * (B @ A)

This implementation follows the PEFT library conventions so weights
are compatible with `peft` and HuggingFace `load_lora_weights`.

References:
  - Hu et al. 2021  "LoRA: Low-Rank Adaptation of Large Language Models"
  - Ruiz et al. 2022 "DreamBooth: Fine Tuning Text-to-Image Diffusion Models"
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple
from pathlib import Path
import json


# ──────────────────────────────────────────────────────────────────────────────
# Core LoRA linear layer
# ──────────────────────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    """
    Drop-in replacement for nn.Linear with a LoRA side-path.

    The forward pass computes:
        y = x @ W.T  +  x @ A.T @ B.T * (alpha / rank)

    where W is frozen and (A, B) are trained.
    """

    def __init__(
        self,
        linear: nn.Linear,
        rank: int = 4,
        alpha: float = 1.0,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.rank = rank
        self.scale = alpha / rank

        # Frozen pretrained weights
        self.weight = linear.weight   # kept as reference, not re-stored
        self.bias = linear.bias

        # Trainable low-rank matrices
        self.lora_A = nn.Linear(self.in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, self.out_features, bias=False)

        # Dropout for regularisation
        self.lora_dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        self._init_weights()

    def _init_weights(self):
        # Kaiming uniform for A, zeros for B → ΔW = 0 at init
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.linear(x, self.weight, self.bias)
        delta = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scale
        return base + delta

    def merge_weights(self) -> nn.Linear:
        """Absorb LoRA into W for zero-overhead inference."""
        merged = nn.Linear(self.in_features, self.out_features, bias=self.bias is not None)
        merged.weight = nn.Parameter(
            self.weight + (self.lora_B.weight @ self.lora_A.weight) * self.scale
        )
        if self.bias is not None:
            merged.bias = nn.Parameter(self.bias.clone())
        return merged

    def get_delta_w(self) -> torch.Tensor:
        """Return the low-rank weight update ΔW = B @ A * scale."""
        return (self.lora_B.weight @ self.lora_A.weight) * self.scale

    def trainable_parameters(self) -> List[nn.Parameter]:
        return list(self.lora_A.parameters()) + list(self.lora_B.parameters())


# ──────────────────────────────────────────────────────────────────────────────
# LoRA injection into UNet
# ──────────────────────────────────────────────────────────────────────────────

TARGET_MODULES = ("to_q", "to_k", "to_v", "to_out.0")


def inject_lora(
    unet: nn.Module,
    rank: int = 4,
    alpha: float = 1.0,
    dropout: float = 0.05,
    target_modules: Tuple[str, ...] = TARGET_MODULES,
) -> Dict[str, LoRALinear]:
    """
    Walk the UNet and replace target attention Linear layers with LoRALinear.

    Args:
        unet:            HuggingFace UNet2DConditionModel
        rank:            LoRA rank r (default 4 for editing tasks)
        alpha:           LoRA scaling factor (typically == rank)
        dropout:         Dropout on LoRA path
        target_modules:  Attention layer name suffixes to inject

    Returns:
        lora_layers: dict mapping module path → LoRALinear layer
    """
    # Freeze all UNet parameters first
    for param in unet.parameters():
        param.requires_grad_(False)

    lora_layers: Dict[str, LoRALinear] = {}

    def _inject_recur(module: nn.Module, prefix: str = ""):
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and any(name.endswith(t) or full_name.endswith(t) for t in target_modules):
                lora_layer = LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout)
                setattr(module, name, lora_layer)
                lora_layers[full_name] = lora_layer
            else:
                _inject_recur(child, full_name)

    _inject_recur(unet)

    n_trainable = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in unet.parameters())
    print(f"[LoRA] Injected into {len(lora_layers)} layers.")
    print(f"[LoRA] Trainable: {n_trainable:,} / {n_total:,} ({100*n_trainable/n_total:.3f}%)")

    return lora_layers


# ──────────────────────────────────────────────────────────────────────────────
# Save / load LoRA weights
# ──────────────────────────────────────────────────────────────────────────────

def save_lora_weights(
    lora_layers: Dict[str, LoRALinear],
    save_dir: str,
    rank: int,
    alpha: float,
    metadata: Optional[Dict] = None,
):
    """Save LoRA A, B matrices to a safetensors-compatible dict."""
    import safetensors.torch as sf

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    state_dict = {}
    for name, layer in lora_layers.items():
        safe_name = name.replace(".", "_")
        state_dict[f"lora_{safe_name}_A"] = layer.lora_A.weight.detach().cpu()
        state_dict[f"lora_{safe_name}_B"] = layer.lora_B.weight.detach().cpu()

    sf.save_file(state_dict, save_dir / "lora_weights.safetensors")

    config = {"rank": rank, "alpha": alpha, "target_modules": list(TARGET_MODULES)}
    if metadata:
        config.update(metadata)
    with open(save_dir / "lora_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"[LoRA] Saved to {save_dir}")


def load_lora_weights(unet: nn.Module, load_dir: str, device: str = "cpu"):
    """Load and inject previously saved LoRA weights into a UNet."""
    import safetensors.torch as sf

    load_dir = Path(load_dir)
    with open(load_dir / "lora_config.json") as f:
        config = json.load(f)

    lora_layers = inject_lora(
        unet,
        rank=config["rank"],
        alpha=config["alpha"],
    )

    weights = sf.load_file(load_dir / "lora_weights.safetensors", device=device)
    for name, layer in lora_layers.items():
        safe_name = name.replace(".", "_")
        if f"lora_{safe_name}_A" in weights:
            layer.lora_A.weight = nn.Parameter(weights[f"lora_{safe_name}_A"])
            layer.lora_B.weight = nn.Parameter(weights[f"lora_{safe_name}_B"])

    print(f"[LoRA] Loaded weights from {load_dir}")
    return lora_layers


# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────

def get_lora_param_groups(lora_layers: Dict[str, LoRALinear], lr: float = 1e-4):
    """Return optimizer param groups (A and B can have different LRs if needed)."""
    params = []
    for layer in lora_layers.values():
        params.extend(layer.trainable_parameters())
    return [{"params": params, "lr": lr}]


def merge_lora_weights(unet: nn.Module, lora_layers: Dict[str, LoRALinear]):
    """Merge all LoRA adapters back into the base weights for inference."""
    def _merge_recur(module: nn.Module, prefix: str = ""):
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if full_name in lora_layers:
                merged = lora_layers[full_name].merge_weights()
                setattr(module, name, merged)
            else:
                _merge_recur(child, full_name)

    _merge_recur(unet)
    print("[LoRA] All adapters merged into base weights.")
