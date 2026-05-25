"""
ControllableEditPipeline — top-level API tying everything together.

Usage:
    pipe = ControllableEditPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0")
    pipe.setup_lora(rank=4)

    result = pipe.edit(
        image=my_pil_image,
        source_prompt="a photo of a living room",
        edit_prompt="a photo of a living room at night",
        cross_attn_alpha=0.8,
        num_inference_steps=50,
        guidance_scale=7.5,
    )
    result.image.save("edited.png")
"""

from __future__ import annotations

import torch
import numpy as np
from PIL import Image
from dataclasses import dataclass
from typing import Optional, Union
from pathlib import Path

from diffusers import (
    StableDiffusionXLPipeline,
    DDIMScheduler,
    AutoencoderKL,
)
from transformers import CLIPTextModel, CLIPTokenizer

from .ddim_inversion import DDIMInverter, DDIMInversionConfig, NullTextInverter
from .lora import inject_lora, save_lora_weights, load_lora_weights, get_lora_param_groups
from ..attention.attention_control import (
    PromptToPromptController,
    MasaCtrlController,
    P2PConfig,
    MasaCtrlConfig,
    register_attention_control,
)


@dataclass
class EditResult:
    image: Image.Image
    latents: Optional[torch.Tensor] = None
    attention_maps: Optional[dict] = None


class ControllableEditPipeline:
    """
    End-to-end controllable image editing pipeline.

    Components:
        1. SDXL UNet backbone (frozen)
        2. LoRA adapters injected into attention Q/K/V/Out projections
        3. DDIM inversion to find z_T from the source image
        4. Prompt-to-Prompt cross-attention injection
        5. Optional MasaCtrl self-attention mutation
        6. Gradio demo app

    Workflow:
        source image + source prompt → DDIM inversion → z_T
        z_T + edit prompt → UNet denoising (with attention control) → edited image
    """

    def __init__(self, pipeline: StableDiffusionXLPipeline):
        self.pipe = pipeline
        self.pipe.scheduler = DDIMScheduler.from_config(pipeline.scheduler.config)
        self.lora_layers = {}
        self._cur_step = 0
        self._p2p = None
        self._masa = None

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype: torch.dtype = torch.float16,
        device: str = "cuda",
        **kwargs,
    ) -> "ControllableEditPipeline":
        pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            use_safetensors=True,
            **kwargs,
        ).to(device)
        pipe.enable_xformers_memory_efficient_attention()
        return cls(pipe)

    # ── LoRA setup ────────────────────────────────────────────────────────────

    def setup_lora(self, rank: int = 4, alpha: float = 1.0, dropout: float = 0.05):
        """Inject LoRA adapters into the UNet. Call before training."""
        self.lora_layers = inject_lora(
            self.pipe.unet,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        )
        return self

    def load_lora(self, load_dir: str):
        """Load pre-trained LoRA weights from disk."""
        self.lora_layers = load_lora_weights(self.pipe.unet, load_dir, device=str(self.pipe.device))
        return self

    def save_lora(self, save_dir: str, metadata: Optional[dict] = None):
        """Save trained LoRA weights."""
        if not self.lora_layers:
            raise RuntimeError("No LoRA layers injected. Call setup_lora() first.")
        save_lora_weights(self.lora_layers, save_dir, rank=4, alpha=1.0, metadata=metadata)

    def get_optimizer(self, lr: float = 1e-4):
        """Return an AdamW optimizer over LoRA parameters only."""
        import torch.optim as optim
        param_groups = get_lora_param_groups(self.lora_layers, lr=lr)
        return optim.AdamW(param_groups, weight_decay=1e-2)

    # ── Image preprocessing ───────────────────────────────────────────────────

    @staticmethod
    def preprocess_image(image: Union[Image.Image, str], size: int = 1024) -> torch.Tensor:
        """Load and normalise image to [-1, 1] tensor."""
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        image = image.resize((size, size), Image.LANCZOS)
        arr = np.array(image).astype(np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
        return tensor

    @staticmethod
    def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
        """Convert [1, 3, H, W] tensor in [0,1] to PIL Image."""
        arr = tensor.squeeze(0).permute(1, 2, 0).float().cpu().numpy()
        arr = (arr * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    # ── Core edit pipeline ────────────────────────────────────────────────────

    @torch.no_grad()
    def edit(
        self,
        image: Union[Image.Image, str],
        source_prompt: str,
        edit_prompt: str,
        negative_prompt: str = "low quality, blurry, distorted",
        cross_attn_alpha: float = 0.8,
        use_masa: bool = False,
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        use_null_text: bool = False,
        image_size: int = 1024,
        seed: Optional[int] = 42,
    ) -> EditResult:
        """
        Edit an image using DDIM inversion + attention control.

        Args:
            image:              PIL image or path to image file
            source_prompt:      prompt describing the original image
            edit_prompt:        prompt describing the desired edit
            negative_prompt:    CFG negative conditioning
            cross_attn_alpha:   P2P injection strength [0, 1]
            use_masa:           whether to also apply MasaCtrl self-attn
            num_inference_steps: denoising steps
            guidance_scale:     CFG scale
            use_null_text:      use null-text inversion (slower, more accurate)
            image_size:         resize input to this square size
            seed:               random seed for reproducibility

        Returns:
            EditResult with edited PIL image
        """
        if seed is not None:
            torch.manual_seed(seed)

        device = self.pipe.device
        image_tensor = self.preprocess_image(image, size=image_size).to(device, dtype=self.pipe.dtype)

        # 1. Set up attention controllers
        p2p_config = P2PConfig(cross_attn_alpha=cross_attn_alpha, end_step=int(num_inference_steps * 0.8))
        self._p2p = PromptToPromptController(p2p_config, attn_res=16)

        if use_masa:
            masa_config = MasaCtrlConfig(start_step=4, end_step=num_inference_steps)
            self._masa = MasaCtrlController(masa_config)

        self._cur_step = 0
        register_attention_control(
            self.pipe.unet,
            p2p_controller=self._p2p,
            masa_controller=self._masa,
            cur_step_fn=lambda: self._cur_step,
        )

        # 2. DDIM inversion
        inv_config = DDIMInversionConfig(
            num_inference_steps=num_inference_steps,
            guidance_scale=1.0,  # No CFG during inversion
        )
        if use_null_text:
            inverter = NullTextInverter(self.pipe, inv_config)
            all_latents, null_embeddings = inverter.invert_with_null_text(image_tensor, source_prompt)
        else:
            inverter = DDIMInverter(self.pipe, inv_config)
            all_latents, _ = inverter.invert(image_tensor, source_prompt)
            null_embeddings = None

        z_T = all_latents[-1]

        # 3. Source pass — cache attention maps
        self._p2p.set_source_pass()
        self._reconstruct(
            z_T=z_T,
            prompt=source_prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
            num_steps=num_inference_steps,
            null_embeddings=null_embeddings,
        )

        # 4. Edit pass — inject source attention maps
        self._p2p.set_edit_pass()
        edited_latents = self._reconstruct(
            z_T=z_T,
            prompt=edit_prompt,
            negative_prompt=negative_prompt,
            guidance_scale=guidance_scale,
            num_steps=num_inference_steps,
        )

        # 5. Decode
        edited_image = inverter.decode_latents(edited_latents)
        return EditResult(
            image=self.tensor_to_pil(edited_image),
            latents=edited_latents,
            attention_maps=self._p2p.get_average_attention(),
        )

    def _reconstruct(
        self,
        z_T: torch.Tensor,
        prompt: str,
        negative_prompt: str,
        guidance_scale: float,
        num_steps: int,
        null_embeddings=None,
    ) -> torch.Tensor:
        """Run the denoising loop from z_T back to z_0."""
        from diffusers import DDIMScheduler
        self.pipe.scheduler.set_timesteps(num_steps)

        device = self.pipe.device
        latents = z_T.clone()

        text_inputs = self.pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_emb = self.pipe.text_encoder(text_inputs.input_ids.to(device))[0]

        uncond_inputs = self.pipe.tokenizer(
            negative_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            return_tensors="pt",
        )
        uncond_emb = self.pipe.text_encoder(uncond_inputs.input_ids.to(device))[0]

        for i, t in enumerate(self.pipe.scheduler.timesteps):
            self._cur_step = i
            latent_input = torch.cat([latents] * 2)
            emb = torch.cat([uncond_emb, text_emb])

            noise_pred = self.pipe.unet(latent_input, t, encoder_hidden_states=emb).sample
            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_text - noise_pred_uncond)

            latents = self.pipe.scheduler.step(noise_pred, t, latents).prev_sample

        return latents

    # ── Visualisation helpers ─────────────────────────────────────────────────

    def visualise_attention(self, token_idx: int = 1, layer: str = "up_cross") -> Image.Image:
        """Render a heatmap of cross-attention for a given token."""
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm

        avg_attn = self._p2p.get_average_attention()
        if layer not in avg_attn:
            raise KeyError(f"Layer '{layer}' not found. Available: {list(avg_attn)}")

        maps = avg_attn[layer]  # [heads, h*w, seq]
        token_map = maps[:, :, token_idx].mean(0)  # [h*w]
        side = int(token_map.shape[0] ** 0.5)
        token_map = token_map.reshape(side, side).numpy()
        token_map = (token_map - token_map.min()) / (token_map.max() - token_map.min() + 1e-8)

        fig, ax = plt.subplots(figsize=(4, 4))
        ax.imshow(token_map, cmap="hot", interpolation="nearest")
        ax.axis("off")
        fig.tight_layout(pad=0)

        from io import BytesIO
        buf = BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        buf.seek(0)
        plt.close(fig)
        return Image.open(buf)
