"""
DDIM Inversion — encodes a real image into the diffusion latent space.

Given an image x0, we run the forward DDPM process in reverse (deterministic)
to find the latent z_T from which the UNet would reconstruct x0.
This lets us edit the image by modifying the conditioning and denoising from z_T.

References:
  - Song et al. 2020 "Denoising Diffusion Implicit Models"
  - Mokady et al. 2022 "Null-text Inversion for Editing Real Images"
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from tqdm import tqdm
from typing import Optional, List, Tuple
from dataclasses import dataclass


@dataclass
class DDIMInversionConfig:
    num_inference_steps: int = 50
    guidance_scale: float = 1.0          # 1.0 = no CFG during inversion
    eta: float = 0.0                      # 0 = deterministic DDIM
    verbose: bool = True


class DDIMInverter:
    """
    Deterministic DDIM inversion.

    Usage:
        inverter = DDIMInverter(pipe, config)
        latents, intermediate = inverter.invert(image, prompt)
        # latents[-1] is z_T; latents[0] is z_0 (reconstructed)
    """

    def __init__(self, pipeline, config: DDIMInversionConfig):
        self.pipe = pipeline
        self.config = config
        self.scheduler = pipeline.scheduler

    @torch.no_grad()
    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """
        Encode a pixel-space image [B, 3, H, W] in [-1, 1] to VAE latents.
        SDXL VAE uses a scaling factor of 0.13025.
        """
        latents = self.pipe.vae.encode(image).latent_dist.mean
        latents = latents * self.pipe.vae.config.scaling_factor
        return latents

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents back to pixel space."""
        latents = latents / self.pipe.vae.config.scaling_factor
        image = self.pipe.vae.decode(latents).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        return image

    def _get_text_embeddings(
        self,
        prompt: str,
        negative_prompt: str = "",
        device: torch.device = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode prompt + negative prompt via CLIP."""
        device = device or self.pipe.device

        text_inputs = self.pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_embeddings = self.pipe.text_encoder(
            text_inputs.input_ids.to(device)
        )[0]

        uncond_inputs = self.pipe.tokenizer(
            negative_prompt,
            padding="max_length",
            max_length=self.pipe.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        uncond_embeddings = self.pipe.text_encoder(
            uncond_inputs.input_ids.to(device)
        )[0]

        return text_embeddings, uncond_embeddings

    @torch.no_grad()
    def invert(
        self,
        image: torch.Tensor,
        prompt: str,
        negative_prompt: str = "",
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Run DDIM inversion.

        Args:
            image:           [1, 3, H, W] float tensor in [-1, 1]
            prompt:          source prompt describing the image content
            negative_prompt: empty string for pure inversion

        Returns:
            all_latents:     list of latents z_0 … z_T (index T is the noise)
            all_attn_maps:   cross-attention maps at each step (for P2P injection)
        """
        device = self.pipe.device
        self.scheduler.set_timesteps(self.config.num_inference_steps)

        # 1. Encode image to latent space
        latents = self.encode_image(image.to(device))

        # 2. Get text conditioning
        text_emb, uncond_emb = self._get_text_embeddings(
            prompt, negative_prompt, device
        )

        # 3. Run forward (noising) pass — DDIM inversion is time-reversed denoising
        all_latents = [latents.clone()]
        timesteps = reversed(self.scheduler.timesteps)

        iterator = tqdm(timesteps, desc="DDIM Inversion") if self.config.verbose else timesteps

        for t in iterator:
            # CFG: combine unconditional and conditional
            latent_input = torch.cat([latents] * 2)
            emb_input = torch.cat([uncond_emb, text_emb])

            noise_pred = self.pipe.unet(
                latent_input,
                t,
                encoder_hidden_states=emb_input,
            ).sample

            noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
            noise_pred = noise_pred_uncond + self.config.guidance_scale * (
                noise_pred_text - noise_pred_uncond
            )

            # Compute next latent (forward direction)
            latents = self._ddim_inversion_step(latents, t, noise_pred)
            all_latents.append(latents.clone())

        return all_latents, text_emb

    def _ddim_inversion_step(
        self,
        latents: torch.Tensor,
        t: torch.Tensor,
        noise_pred: torch.Tensor,
    ) -> torch.Tensor:
        """Single DDIM inversion step (forward noising)."""
        alpha_prod_t = self.scheduler.alphas_cumprod[t]
        # Next timestep in the forward direction
        next_t = t - self.scheduler.config.num_train_timesteps // self.config.num_inference_steps
        alpha_prod_t_next = (
            self.scheduler.alphas_cumprod[next_t]
            if next_t >= 0
            else self.scheduler.final_alpha_cumprod
        )

        beta_prod_t = 1 - alpha_prod_t

        # Predicted x_0
        pred_x0 = (latents - beta_prod_t**0.5 * noise_pred) / alpha_prod_t**0.5

        # Direction to x_t
        pred_dir = (1 - alpha_prod_t_next) ** 0.5 * noise_pred

        # Next latent
        latents_next = alpha_prod_t_next**0.5 * pred_x0 + pred_dir
        return latents_next


class NullTextInverter(DDIMInverter):
    """
    Null-text inversion (Mokady et al. 2022).

    Optimises the unconditional text embedding at each timestep
    so that the reconstruction from z_T exactly matches x_0.
    Enables high-fidelity editing of real photographs.
    """

    def __init__(self, pipeline, config: DDIMInversionConfig, lr: float = 1e-2, num_inner_steps: int = 10):
        super().__init__(pipeline, config)
        self.lr = lr
        self.num_inner_steps = num_inner_steps

    def invert_with_null_text(
        self,
        image: torch.Tensor,
        prompt: str,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Full null-text inversion pipeline.

        Returns:
            all_latents:        forward latent trajectory z_0 … z_T
            null_text_embeddings: optimised uncond embeddings per step
        """
        # 1. Standard DDIM inversion to get z_T
        all_latents, text_emb = self.invert(image, prompt)

        device = self.pipe.device
        self.scheduler.set_timesteps(self.config.num_inference_steps)

        # 2. Initialise null-text embeddings (one per timestep)
        null_text_emb = self.pipe.text_encoder(
            self.pipe.tokenizer(
                "",
                padding="max_length",
                max_length=self.pipe.tokenizer.model_max_length,
                return_tensors="pt",
            ).input_ids.to(device)
        )[0].detach().clone()

        null_embeddings = [null_text_emb.clone() for _ in self.scheduler.timesteps]

        # 3. Optimise each null embedding to minimise reconstruction error
        latents = all_latents[-1].clone()  # start from z_T

        for i, t in enumerate(tqdm(reversed(self.scheduler.timesteps), desc="Null-text opt")):
            z_prev = all_latents[-(i + 2)]   # target reconstruction at previous step
            null_emb = null_embeddings[i].requires_grad_(True)
            optimizer = torch.optim.Adam([null_emb], lr=self.lr)

            for _ in range(self.num_inner_steps):
                optimizer.zero_grad()
                latent_input = torch.cat([latents] * 2)
                emb_input = torch.cat([null_emb, text_emb])

                noise_pred = self.pipe.unet(latent_input, t, encoder_hidden_states=emb_input).sample
                noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
                noise_pred = noise_pred_uncond + self.config.guidance_scale * (
                    noise_pred_text - noise_pred_uncond
                )

                z_prev_pred = self._ddim_inversion_step(latents, t, noise_pred)
                loss = F.mse_loss(z_prev_pred, z_prev)
                loss.backward()
                optimizer.step()

            null_embeddings[i] = null_emb.detach()
            latents = z_prev.clone()

        return all_latents, null_embeddings
