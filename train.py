"""
Training script for LoRA fine-tuning on image editing pairs.

What we're training:
    A set of LoRA adapter matrices (A, B) injected into the attention layers
    of SDXL's UNet. The adapters learn editing-specific behaviour — how to
    faithfully follow a local edit prompt while preserving unedited regions.

Dataset format (InstructPix2Pix / custom pairs):
    Each sample is a dict with:
        "input_image":   PIL image — the original
        "edited_image":  PIL image — the target (ground truth edit)
        "edit_prompt":   str — description of the edit ("make it sunset")
        "source_prompt": str — description of the original ("daytime cityscape")

Loss:
    Standard diffusion denoising loss (MSE on noise prediction) applied to
    latents of the EDITED image, conditioned on the edit prompt.
    We optionally add an attention consistency loss that encourages
    cross-attention maps to match between source and edit passes.

Run:
    python scripts/train.py \
        --data_dir /path/to/dataset \
        --output_dir ./checkpoints \
        --num_epochs 10 \
        --batch_size 1 \
        --lr 1e-4 \
        --rank 4
"""

import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
import wandb
from typing import Optional

from src.models.pipeline import ControllableEditPipeline
from src.models.lora import get_lora_param_groups
from src.utils.metrics import compute_lpips, compute_clip_similarity


# ──────────────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────────────

class ImageEditDataset(Dataset):
    """
    Dataset of (source_image, edited_image, prompt) triplets.

    Expected directory layout:
        data_dir/
            metadata.json          ← list of {input, edited, edit_prompt, source_prompt}
            images/
                00001_input.jpg
                00001_edited.jpg
                ...
    """

    def __init__(self, data_dir: str, image_size: int = 1024):
        self.data_dir = Path(data_dir)
        self.image_size = image_size

        meta_path = self.data_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"metadata.json not found in {data_dir}")

        with open(meta_path) as f:
            self.samples = json.load(f)

        print(f"[Dataset] Loaded {len(self.samples)} samples from {data_dir}")

    def __len__(self):
        return len(self.samples)

    def _load_image(self, path: str) -> torch.Tensor:
        img = Image.open(self.data_dir / "images" / path).convert("RGB")
        img = img.resize((self.image_size, self.image_size), Image.LANCZOS)
        arr = np.array(img).astype(np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        return {
            "input_image": self._load_image(s["input"]),
            "edited_image": self._load_image(s["edited"]),
            "edit_prompt": s["edit_prompt"],
            "source_prompt": s.get("source_prompt", ""),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Using device: {device}")

    # 1. Load pipeline and inject LoRA
    print("[Train] Loading SDXL pipeline...")
    edit_pipe = ControllableEditPipeline.from_pretrained(
        args.model_id,
        torch_dtype=torch.float32 if device.type == "cpu" else torch.float16,
        device=str(device),
    )
    edit_pipe.setup_lora(rank=args.rank, alpha=args.rank, dropout=args.lora_dropout)

    pipe = edit_pipe.pipe
    vae = pipe.vae
    unet = pipe.unet
    text_encoder = pipe.text_encoder
    tokenizer = pipe.tokenizer
    scheduler = pipe.scheduler
    scheduler.set_timesteps(1000)

    # 2. Dataset and dataloader
    dataset = ImageEditDataset(args.data_dir, image_size=args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # 3. Optimizer — LoRA params only
    optimizer = torch.optim.AdamW(
        get_lora_param_groups(edit_pipe.lora_layers, lr=args.lr),
        weight_decay=args.weight_decay,
    )
    scheduler_lr = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.num_epochs * len(loader)
    )

    # 4. Logging
    if args.wandb:
        wandb.init(project="controllable-image-editing", config=vars(args))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 5. Training loop
    global_step = 0
    for epoch in range(args.num_epochs):
        unet.train()
        epoch_loss = 0.0

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.num_epochs}")
        for batch in pbar:
            optimizer.zero_grad()

            edited_imgs = batch["edited_image"].to(device, dtype=pipe.dtype)
            edit_prompts = batch["edit_prompt"]

            # ── Encode images to latent space ──────────────────────────────
            with torch.no_grad():
                latents = vae.encode(edited_imgs).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

            # ── Sample random timestep ─────────────────────────────────────
            bsz = latents.shape[0]
            t = torch.randint(0, scheduler.config.num_train_timesteps, (bsz,), device=device).long()

            # ── Add noise ──────────────────────────────────────────────────
            noise = torch.randn_like(latents)
            noisy_latents = scheduler.add_noise(latents, noise, t)

            # ── Text conditioning ──────────────────────────────────────────
            with torch.no_grad():
                text_inputs = tokenizer(
                    edit_prompts,
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )
                text_emb = text_encoder(text_inputs.input_ids.to(device))[0]

            # ── UNet forward ───────────────────────────────────────────────
            noise_pred = unet(noisy_latents, t, encoder_hidden_states=text_emb).sample

            # ── Diffusion loss ─────────────────────────────────────────────
            loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")

            # ── Optional attention consistency regularisation ──────────────
            if args.attn_loss_weight > 0:
                attn_loss = compute_attention_consistency_loss(unet)
                loss = loss + args.attn_loss_weight * attn_loss

            # ── Backprop ───────────────────────────────────────────────────
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in unet.parameters() if p.requires_grad],
                args.max_grad_norm,
            )
            optimizer.step()
            scheduler_lr.step()

            epoch_loss += loss.item()
            global_step += 1

            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler_lr.get_last_lr()[0]:.2e}")

            if args.wandb:
                wandb.log({"train/loss": loss.item(), "train/lr": scheduler_lr.get_last_lr()[0]}, step=global_step)

            # ── Checkpoint ────────────────────────────────────────────────
            if global_step % args.save_every == 0:
                ckpt_dir = output_dir / f"step_{global_step:06d}"
                edit_pipe.save_lora(str(ckpt_dir), metadata={"step": global_step, "epoch": epoch})
                print(f"\n[Train] Checkpoint saved to {ckpt_dir}")

        avg_loss = epoch_loss / len(loader)
        print(f"[Train] Epoch {epoch+1} complete. Avg loss: {avg_loss:.4f}")

    # 6. Final save
    edit_pipe.save_lora(str(output_dir / "final"), metadata={"epochs": args.num_epochs})
    print(f"[Train] Training complete. Final weights saved to {output_dir / 'final'}")

    if args.wandb:
        wandb.finish()


def compute_attention_consistency_loss(unet) -> torch.Tensor:
    """
    Penalise large deviation between source and edit cross-attention maps.
    This encourages the model to preserve spatial structure during edits.
    (Placeholder — requires storing source maps in a controller.)
    """
    return torch.tensor(0.0, requires_grad=True)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train LoRA for controllable image editing")
    p.add_argument("--model_id", default="stabilityai/stable-diffusion-xl-base-1.0")
    p.add_argument("--data_dir", required=True, help="Path to dataset directory")
    p.add_argument("--output_dir", default="./checkpoints")
    p.add_argument("--num_epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--rank", type=int, default=4, help="LoRA rank")
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--image_size", type=int, default=1024)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--attn_loss_weight", type=float, default=0.01)
    p.add_argument("--wandb", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
