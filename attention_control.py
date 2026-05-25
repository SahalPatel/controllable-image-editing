"""
Attention Control — the heart of disentangled image editing.

Two complementary strategies are implemented here:

1. Prompt-to-Prompt (Hertz et al. 2022)
   - Injects cross-attention maps from the source pass into the edit pass.
   - Spatial structure of the source image is preserved because cross-attention
     maps encode WHERE each concept is generated.
   - Soft control: blend factor α lets you interpolate between full injection
     (structure preserved) and free generation (edit prompt drives everything).

2. MasaCtrl (Cao et al. 2023)
   - Mutual self-attention control for non-rigid edits (pose, style, appearance).
   - Replaces the Keys and Values in self-attention of the edit branch with
     those from the source branch, so texture + fine detail transfer.

Both are implemented as hooks injected into the UNet's attention layers,
making them drop-in compatible with any HuggingFace diffusers pipeline.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Optional, Dict, List, Callable
from dataclasses import dataclass, field


# ──────────────────────────────────────────────────────────────────────────────
# Attention store — captures Q, K, V, and attention maps during forward passes
# ──────────────────────────────────────────────────────────────────────────────

class AttentionStore:
    """
    Registers forward hooks on all cross- and self-attention layers in the UNet.
    Call .step_callback() after each denoising step to aggregate maps.
    """

    def __init__(self, attn_res: int = 16):
        self.attn_res = attn_res         # capture maps at this spatial resolution
        self.step_store: Dict[str, List[torch.Tensor]] = self._init_store()
        self.attention_store: Dict[str, List[torch.Tensor]] = {}
        self.cur_step = 0

    def _init_store(self):
        return {
            "down_cross": [],
            "mid_cross": [],
            "up_cross": [],
            "down_self": [],
            "mid_self": [],
            "up_self": [],
        }

    def __call__(
        self,
        attn: torch.Tensor,         # [B*heads, seq_len, seq_len]
        is_cross: bool,
        place_in_unet: str,         # "down" | "mid" | "up"
        queries: Optional[torch.Tensor] = None,
        keys: Optional[torch.Tensor] = None,
        values: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        key = f"{place_in_unet}_{'cross' if is_cross else 'self'}"
        # Only store if spatial resolution matches target
        if attn.shape[1] == self.attn_res ** 2:
            self.step_store[key].append(attn.detach().cpu())
        return attn

    def step_callback(self, attn: torch.Tensor) -> torch.Tensor:
        """Called after every denoising step — moves step store to main store."""
        self.between_steps()
        return attn

    def between_steps(self):
        for key in self.step_store:
            if key not in self.attention_store:
                self.attention_store[key] = []
            self.attention_store[key].append(self.step_store[key])
        self.step_store = self._init_store()
        self.cur_step += 1

    def get_average_attention(self) -> Dict[str, torch.Tensor]:
        """Return cross-attention maps averaged over all stored timesteps."""
        avg = {}
        for key, maps_per_step in self.attention_store.items():
            if maps_per_step:
                # Each entry is a list of [B*h, s, s] tensors
                stacked = [torch.stack(step_maps).mean(0) for step_maps in maps_per_step]
                avg[key] = torch.stack(stacked).mean(0)
        return avg

    def reset(self):
        self.step_store = self._init_store()
        self.attention_store = {}
        self.cur_step = 0


# ──────────────────────────────────────────────────────────────────────────────
# Prompt-to-Prompt attention controller
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class P2PConfig:
    # Blend weight: 1.0 = full injection, 0.0 = no injection
    cross_attn_alpha: float = 0.8
    # Which denoising steps to apply injection (early steps matter most)
    start_step: int = 0
    end_step: int = 40
    # Whether to also inject self-attention (for stronger structure)
    inject_self_attn: bool = False
    # Token indices to replace with edit prompt (None = all)
    edit_token_indices: Optional[List[int]] = None


class PromptToPromptController(AttentionStore):
    """
    Prompt-to-Prompt cross-attention injection.

    During the source pass, we cache the cross-attention maps.
    During the edit pass, we replace (or blend) the edit maps with source maps,
    so the spatial layout of objects is preserved while semantics change.
    """

    def __init__(self, config: P2PConfig, attn_res: int = 16):
        super().__init__(attn_res=attn_res)
        self.config = config
        self._source_maps: Dict[str, torch.Tensor] = {}
        self._is_source_pass = True

    def set_source_pass(self):
        """Call before denoising the source image to cache its attention maps."""
        self._is_source_pass = True
        self.reset()

    def set_edit_pass(self):
        """Call before denoising the edited image to inject source maps."""
        self._is_source_pass = False
        # Save the source maps before resetting step store
        self._source_maps = {k: v for k, v in self.attention_store.items()}
        self.reset()

    def __call__(
        self,
        attn: torch.Tensor,
        is_cross: bool,
        place_in_unet: str,
        step: int = 0,
        **kwargs,
    ) -> torch.Tensor:
        # Always store maps
        super().__call__(attn, is_cross, place_in_unet)

        # During edit pass: inject source cross-attention maps
        if (
            not self._is_source_pass
            and is_cross
            and self.config.start_step <= step <= self.config.end_step
        ):
            key = f"{place_in_unet}_cross"
            if key in self._source_maps and self._source_maps[key]:
                src = self._source_maps[key][-1]
                if isinstance(src, list):
                    src = src[0]
                src = src.to(attn.device)

                if src.shape == attn.shape:
                    alpha = self.config.cross_attn_alpha
                    if self.config.edit_token_indices is not None:
                        # Only replace attention for selected tokens
                        mask = torch.zeros_like(attn)
                        mask[:, :, self.config.edit_token_indices] = 1.0
                        attn = (1 - mask * alpha) * attn + mask * alpha * src
                    else:
                        attn = (1 - alpha) * attn + alpha * src

        return attn


# ──────────────────────────────────────────────────────────────────────────────
# MasaCtrl — Mutual Self-Attention Control
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class MasaCtrlConfig:
    # Denoising steps to apply mutual self-attention (later steps = finer details)
    start_step: int = 4
    end_step: int = 50
    # Which UNet layers to apply control to ("up" layers work best)
    apply_to: List[str] = field(default_factory=lambda: ["up"])
    # Masking: only transfer keys/values inside an attention-derived mask
    use_mask: bool = False
    mask_threshold: float = 0.3


class MasaCtrlController:
    """
    MasaCtrl mutual self-attention.

    The source image's self-attention Keys and Values are used in the edit
    branch, so fine structural details (hair, texture, shading) transfer
    while the semantic content follows the edit prompt.

    This is most effective for appearance editing (style transfer, colour
    change, relighting) rather than object-level spatial edits.
    """

    def __init__(self, config: MasaCtrlConfig):
        self.config = config
        self._source_keys: Dict[str, torch.Tensor] = {}
        self._source_values: Dict[str, torch.Tensor] = {}
        self.cur_step = 0

    def cache_source(self, place_in_unet: str, keys: torch.Tensor, values: torch.Tensor):
        """Store source K, V tensors for later injection."""
        self._source_keys[place_in_unet] = keys.detach()
        self._source_values[place_in_unet] = values.detach()

    def inject(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        place_in_unet: str,
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Replace edit K, V with source K, V when within active step range.
        Returns (modified_keys, modified_values).
        """
        if (
            place_in_unet in self.config.apply_to
            and self.config.start_step <= step <= self.config.end_step
            and place_in_unet in self._source_keys
        ):
            src_k = self._source_keys[place_in_unet].to(keys.device)
            src_v = self._source_values[place_in_unet].to(values.device)

            if src_k.shape == keys.shape:
                if self.config.use_mask:
                    # Build attention-derived mask from query similarity
                    sim = torch.einsum("bhid,bhjd->bhij", queries, src_k) / (queries.shape[-1] ** 0.5)
                    mask = (sim.softmax(-1).mean(1).mean(-1) > self.config.mask_threshold).float()
                    mask = mask.unsqueeze(-1).unsqueeze(-1)
                    keys = mask * src_k + (1 - mask) * keys
                    values = mask * src_v + (1 - mask) * values
                else:
                    keys = src_k
                    values = src_v

        return keys, values


# ──────────────────────────────────────────────────────────────────────────────
# Hook registration utility
# ──────────────────────────────────────────────────────────────────────────────

def register_attention_control(
    unet,
    p2p_controller: Optional[PromptToPromptController] = None,
    masa_controller: Optional[MasaCtrlController] = None,
    cur_step_fn: Optional[Callable[[], int]] = None,
):
    """
    Monkey-patches all BasicTransformerBlock attention processors in the UNet
    to route through our custom controllers.

    Args:
        unet:             HuggingFace diffusers UNet2DConditionModel
        p2p_controller:   Prompt-to-Prompt controller (cross-attn injection)
        masa_controller:  MasaCtrl controller (self-attn K/V replacement)
        cur_step_fn:      callable returning the current denoising step index
    """
    def make_processor(place_in_unet: str, is_cross: bool):
        class CustomAttnProcessor:
            def __call__(self, attn_layer, hidden_states, encoder_hidden_states=None, attention_mask=None, **kwargs):
                batch_size, seq_len, _ = hidden_states.shape
                h = attn_layer.heads

                q = attn_layer.to_q(hidden_states)
                context = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
                k = attn_layer.to_k(context)
                v = attn_layer.to_v(context)

                step = cur_step_fn() if cur_step_fn else 0

                # MasaCtrl: cache source K/V then inject on edit pass
                if masa_controller is not None and not is_cross:
                    if masa_controller.cur_step == 0:
                        masa_controller.cache_source(place_in_unet, k, v)
                    else:
                        k, v = masa_controller.inject(q, k, v, place_in_unet, step)

                # Reshape for multi-head attention
                def reshape(t):
                    t = t.reshape(batch_size, -1, h, attn_layer.head_dim).permute(0, 2, 1, 3)
                    return t.reshape(batch_size * h, -1, attn_layer.head_dim)

                q, k, v = reshape(q), reshape(k), reshape(v)

                sim = torch.einsum("b i d, b j d -> b i j", q, k) * attn_layer.scale
                if attention_mask is not None:
                    sim = sim + attention_mask

                attn_weights = sim.softmax(-1)

                # P2P: inject source cross-attention maps
                if p2p_controller is not None and is_cross:
                    attn_weights = p2p_controller(attn_weights, is_cross, place_in_unet, step)

                out = torch.einsum("b i j, b j d -> b i d", attn_weights, v)
                out = out.reshape(batch_size, h, -1, attn_layer.head_dim).permute(0, 2, 1, 3)
                out = out.reshape(batch_size, -1, attn_layer.inner_dim)
                return attn_layer.to_out[0](out)

        return CustomAttnProcessor()

    def register_recur(net, place):
        for name, module in net.named_children():
            loc = place
            if "attn1" in name:
                module.processor = make_processor(loc, is_cross=False)
            elif "attn2" in name:
                module.processor = make_processor(loc, is_cross=True)
            if "down" in name:
                loc = "down"
            elif "mid" in name:
                loc = "mid"
            elif "up" in name:
                loc = "up"
            register_recur(module, loc)

    register_recur(unet, "mid")
    print("[AttentionControl] Hooks registered on UNet attention layers.")
