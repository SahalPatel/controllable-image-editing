"""
Quick inference script — run a single edit from the command line.

Examples:
    # Zero-shot edit (no LoRA)
    python scripts/infer.py \
        --image bedroom.jpg \
        --source_prompt "a photo of a bedroom" \
        --edit_prompt "a photo of a bedroom at night" \
        --output output.png

    # With fine-tuned LoRA
    python scripts/infer.py \
        --image bedroom.jpg \
        --source_prompt "a photo of a bedroom" \
        --edit_prompt "a photo of a bedroom at night" \
        --lora_dir ./checkpoints/final \
        --output output.png \
        --cross_attn_alpha 0.8 \
        --guidance_scale 7.5

    # Visualise attention maps
    python scripts/infer.py ... --show_attention --attn_token 3
"""

import argparse
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.pipeline import ControllableEditPipeline


def main():
    parser = argparse.ArgumentParser(description="Controllable image editing inference")

    # Required
    parser.add_argument("--image", required=True, help="Path to source image")
    parser.add_argument("--source_prompt", required=True, help="Prompt describing the source image")
    parser.add_argument("--edit_prompt", required=True, help="Prompt describing the desired edit")

    # Optional
    parser.add_argument("--output", default="output.png", help="Output path for edited image")
    parser.add_argument("--lora_dir", default=None, help="Path to LoRA checkpoint directory")
    parser.add_argument("--model_id", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--negative_prompt", default="low quality, blurry, distorted")
    parser.add_argument("--cross_attn_alpha", type=float, default=0.8, help="P2P injection strength [0,1]")
    parser.add_argument("--guidance_scale", type=float, default=7.5)
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_masa", action="store_true", help="Apply MasaCtrl self-attention control")
    parser.add_argument("--use_null_text", action="store_true", help="Use null-text inversion (slower, more accurate)")
    parser.add_argument("--show_attention", action="store_true", help="Save cross-attention heatmap")
    parser.add_argument("--attn_token", type=int, default=1, help="Token index to visualise attention for")

    args = parser.parse_args()

    print(f"[Infer] Loading pipeline on {args.device}...")
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    pipe = ControllableEditPipeline.from_pretrained(
        args.model_id, torch_dtype=dtype, device=args.device
    )

    if args.lora_dir:
        print(f"[Infer] Loading LoRA from {args.lora_dir}")
        pipe.load_lora(args.lora_dir)
    else:
        print("[Infer] No LoRA — using base SDXL with attention control")

    print(f"[Infer] Editing: {args.image}")
    print(f"[Infer]   Source: {args.source_prompt}")
    print(f"[Infer]   Edit:   {args.edit_prompt}")

    result = pipe.edit(
        image=args.image,
        source_prompt=args.source_prompt,
        edit_prompt=args.edit_prompt,
        negative_prompt=args.negative_prompt,
        cross_attn_alpha=args.cross_attn_alpha,
        use_masa=args.use_masa,
        num_inference_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        use_null_text=args.use_null_text,
        seed=args.seed,
    )

    output_path = Path(args.output)
    result.image.save(output_path)
    print(f"[Infer] ✅ Saved edited image to {output_path}")

    if args.show_attention:
        attn_path = output_path.with_name(output_path.stem + "_attention.png")
        attn_img = pipe.visualise_attention(token_idx=args.attn_token, layer="up_cross")
        attn_img.save(attn_path)
        print(f"[Infer] 📊 Saved attention heatmap to {attn_path}")


if __name__ == "__main__":
    main()
