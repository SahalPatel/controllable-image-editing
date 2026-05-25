"""
Gradio web demo for Controllable Image Editing.

Run:
    python gradio_app/app.py --lora_dir ./checkpoints/final

Features:
  - Upload source image
  - Describe the source and your desired edit
  - Tune P2P injection strength, guidance scale, seed
  - Toggle MasaCtrl for appearance / style edits
  - View side-by-side: original | edited | attention heatmap
"""

import gradio as gr
import torch
from PIL import Image
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.pipeline import ControllableEditPipeline

# ──────────────────────────────────────────────────────────────────────────────
# Load pipeline (cached at module level)
# ──────────────────────────────────────────────────────────────────────────────

def load_pipeline(lora_dir: str = None, device: str = "cuda") -> ControllableEditPipeline:
    print("[Demo] Loading pipeline...")
    pipe = ControllableEditPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device=device,
    )
    if lora_dir:
        print(f"[Demo] Loading LoRA weights from {lora_dir}")
        pipe.load_lora(lora_dir)
    else:
        print("[Demo] No LoRA weights provided — using base SDXL with attention control only")
    return pipe


PIPE: ControllableEditPipeline = None


def get_pipe():
    global PIPE
    if PIPE is None:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--lora_dir", default=None)
        parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        args, _ = parser.parse_known_args()
        PIPE = load_pipeline(lora_dir=args.lora_dir, device=args.device)
    return PIPE


# ──────────────────────────────────────────────────────────────────────────────
# Inference function
# ──────────────────────────────────────────────────────────────────────────────

def run_edit(
    image: Image.Image,
    source_prompt: str,
    edit_prompt: str,
    negative_prompt: str,
    cross_attn_alpha: float,
    guidance_scale: float,
    num_steps: int,
    use_masa: bool,
    use_null_text: bool,
    seed: int,
    show_attn_token: int,
):
    if image is None:
        return None, None, "⚠️ Please upload an image."
    if not source_prompt.strip():
        return None, None, "⚠️ Please describe the source image."
    if not edit_prompt.strip():
        return None, None, "⚠️ Please describe your desired edit."

    pipe = get_pipe()

    try:
        result = pipe.edit(
            image=image,
            source_prompt=source_prompt,
            edit_prompt=edit_prompt,
            negative_prompt=negative_prompt,
            cross_attn_alpha=cross_attn_alpha,
            use_masa=use_masa,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            use_null_text=use_null_text,
            seed=int(seed),
        )

        # Attention heatmap for the requested token index
        try:
            attn_img = pipe.visualise_attention(token_idx=show_attn_token, layer="up_cross")
        except Exception:
            attn_img = None

        return result.image, attn_img, "✅ Edit complete!"

    except Exception as e:
        import traceback
        return None, None, f"❌ Error: {str(e)}\n\n{traceback.format_exc()}"


# ──────────────────────────────────────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────────────────────────────────────

DESCRIPTION = """
# 🎨 Controllable Image Editing
### DDIM Inversion + Prompt-to-Prompt + LoRA Fine-tuning

Edit real photographs with text prompts while preserving spatial structure.

**How it works:**
1. Your image is inverted into the diffusion latent space (DDIM inversion)
2. Cross-attention maps from the source pass are injected into the edit pass (Prompt-to-Prompt)
3. Only the regions relevant to your edit prompt are modified
4. Optional LoRA fine-tuning improves edit fidelity for specific domains

**Tips:**
- Keep the source and edit prompts similar (change only what you want edited)
- Higher `cross_attn_alpha` → more structure preserved, less edit freedom
- Use MasaCtrl for style / appearance edits (colour, texture, relighting)
"""

EXAMPLES = [
    ["assets/bedroom.jpg", "a photo of a bedroom", "a photo of a bedroom at night", "", 0.8, 7.5, 50, False, False, 42, 1],
    ["assets/street.jpg", "a street in summer", "a street in winter with snow", "", 0.75, 7.5, 50, False, False, 42, 1],
    ["assets/portrait.jpg", "a portrait of a person", "a portrait of a person wearing sunglasses", "", 0.7, 7.5, 50, True, False, 42, 3],
]


def build_demo():
    with gr.Blocks(
        title="Controllable Image Editing",
        theme=gr.themes.Soft(primary_hue="violet", secondary_hue="blue"),
        css="""
        .gr-button-primary { background: linear-gradient(90deg, #7c3aed, #2563eb); color: white; border: none; }
        .output-panel { border-radius: 12px; overflow: hidden; }
        """,
    ) as demo:
        gr.Markdown(DESCRIPTION)

        with gr.Row():
            # ── Left: inputs ──────────────────────────────────────────────
            with gr.Column(scale=1):
                image_input = gr.Image(type="pil", label="Source image", height=400)

                source_prompt = gr.Textbox(
                    label="Source prompt",
                    placeholder="Describe what's in the image...",
                    lines=2,
                )
                edit_prompt = gr.Textbox(
                    label="Edit prompt",
                    placeholder="Describe the desired edit...",
                    lines=2,
                )
                negative_prompt = gr.Textbox(
                    label="Negative prompt",
                    value="low quality, blurry, distorted, watermark",
                    lines=1,
                )

                with gr.Accordion("Advanced settings", open=False):
                    cross_attn_alpha = gr.Slider(
                        minimum=0.0, maximum=1.0, value=0.8, step=0.05,
                        label="Cross-attention injection α (P2P strength)",
                        info="Higher = preserve more structure; lower = more freedom for edit"
                    )
                    guidance_scale = gr.Slider(
                        minimum=1.0, maximum=20.0, value=7.5, step=0.5,
                        label="Guidance scale (CFG)"
                    )
                    num_steps = gr.Slider(
                        minimum=10, maximum=100, value=50, step=5,
                        label="Denoising steps"
                    )
                    seed = gr.Number(label="Seed", value=42, precision=0)
                    use_masa = gr.Checkbox(
                        label="MasaCtrl (style / appearance edits)",
                        value=False,
                        info="Transfers fine texture from source. Best for relighting, style."
                    )
                    use_null_text = gr.Checkbox(
                        label="Null-text inversion (slower, more accurate)",
                        value=False,
                        info="Optimises unconditional embedding for better reconstruction fidelity"
                    )
                    show_attn_token = gr.Number(
                        label="Attention heatmap token index",
                        value=1, precision=0,
                        info="Token position in edit prompt to visualise attention for"
                    )

                run_btn = gr.Button("✨ Edit image", variant="primary", size="lg")

            # ── Right: outputs ────────────────────────────────────────────
            with gr.Column(scale=1):
                with gr.Row():
                    output_image = gr.Image(label="Edited image", height=400, elem_classes="output-panel")
                    attn_image = gr.Image(label="Attention heatmap", height=400)

                status_text = gr.Textbox(label="Status", interactive=False, lines=1)

        # Examples
        gr.Examples(
            examples=EXAMPLES,
            inputs=[
                image_input, source_prompt, edit_prompt, negative_prompt,
                cross_attn_alpha, guidance_scale, num_steps, use_masa,
                use_null_text, seed, show_attn_token,
            ],
            outputs=[output_image, attn_image, status_text],
            fn=run_edit,
            cache_examples=False,
        )

        run_btn.click(
            fn=run_edit,
            inputs=[
                image_input, source_prompt, edit_prompt, negative_prompt,
                cross_attn_alpha, guidance_scale, num_steps, use_masa,
                use_null_text, seed, show_attn_token,
            ],
            outputs=[output_image, attn_image, status_text],
        )

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.queue(max_size=3).launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        show_error=True,
    )
