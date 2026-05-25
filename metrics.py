"""
Evaluation metrics for image editing quality.

Metrics used:
  - LPIPS (Learned Perceptual Image Patch Similarity) — perceptual faithfulness
  - CLIP Similarity — semantic alignment between edit prompt and output
  - SSIM — structural similarity to source (measures preservation)
  - DINO Self-Similarity — measures content consistency (no reference needed)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Union, List, Optional

try:
    import lpips as lpips_lib
    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False

try:
    import clip as clip_lib
    HAS_CLIP = True
except ImportError:
    HAS_CLIP = False


# ──────────────────────────────────────────────────────────────────────────────
# LPIPS
# ──────────────────────────────────────────────────────────────────────────────

_lpips_model = None

def get_lpips_model(device: str = "cpu"):
    global _lpips_model
    if _lpips_model is None:
        if not HAS_LPIPS:
            raise ImportError("Install lpips: pip install lpips")
        _lpips_model = lpips_lib.LPIPS(net="alex").to(device)
    return _lpips_model


def compute_lpips(
    img_a: Union[Image.Image, torch.Tensor],
    img_b: Union[Image.Image, torch.Tensor],
    device: str = "cpu",
) -> float:
    """
    Compute LPIPS between two images (lower = more perceptually similar).
    Inputs can be PIL images or [1, 3, H, W] tensors in [-1, 1].
    """
    model = get_lpips_model(device)

    def to_tensor(img):
        if isinstance(img, Image.Image):
            arr = np.array(img.resize((256, 256))).astype(np.float32) / 127.5 - 1.0
            return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
        return img.to(device)

    with torch.no_grad():
        score = model(to_tensor(img_a), to_tensor(img_b))
    return score.item()


# ──────────────────────────────────────────────────────────────────────────────
# CLIP similarity
# ──────────────────────────────────────────────────────────────────────────────

_clip_model = None
_clip_preprocess = None

def get_clip_model(device: str = "cpu"):
    global _clip_model, _clip_preprocess
    if _clip_model is None:
        if not HAS_CLIP:
            raise ImportError("Install CLIP: pip install git+https://github.com/openai/CLIP.git")
        _clip_model, _clip_preprocess = clip_lib.load("ViT-B/32", device=device)
    return _clip_model, _clip_preprocess


def compute_clip_similarity(
    image: Union[Image.Image, torch.Tensor],
    prompt: str,
    device: str = "cpu",
) -> float:
    """
    Cosine similarity between CLIP image embedding and text embedding.
    Higher = better alignment between image and edit prompt.
    """
    model, preprocess = get_clip_model(device)

    if isinstance(image, torch.Tensor):
        arr = (image.squeeze(0).permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
        image = Image.fromarray(arr)

    with torch.no_grad():
        img_tensor = preprocess(image).unsqueeze(0).to(device)
        img_emb = model.encode_image(img_tensor)
        img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

        text_tokens = clip_lib.tokenize([prompt]).to(device)
        txt_emb = model.encode_text(text_tokens)
        txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)

        similarity = (img_emb * txt_emb).sum().item()
    return similarity


# ──────────────────────────────────────────────────────────────────────────────
# SSIM (structural similarity)
# ──────────────────────────────────────────────────────────────────────────────

def compute_ssim(img_a: Image.Image, img_b: Image.Image) -> float:
    """
    Compute SSIM between two PIL images (higher = more structurally similar).
    Used to measure how well unedited regions are preserved.
    """
    try:
        from skimage.metrics import structural_similarity as ssim
    except ImportError:
        raise ImportError("Install scikit-image: pip install scikit-image")

    a = np.array(img_a.resize((512, 512)).convert("RGB")).astype(np.float32) / 255.0
    b = np.array(img_b.resize((512, 512)).convert("RGB")).astype(np.float32) / 255.0
    return ssim(a, b, channel_axis=2, data_range=1.0)


# ──────────────────────────────────────────────────────────────────────────────
# Full evaluation suite
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_edit(
    source_image: Image.Image,
    edited_image: Image.Image,
    edit_prompt: str,
    device: str = "cpu",
) -> dict:
    """
    Run all metrics on an edit result.

    Returns:
        dict with lpips, clip_sim, ssim scores
    """
    results = {}

    try:
        results["lpips"] = compute_lpips(source_image, edited_image, device)
    except Exception as e:
        results["lpips"] = None
        results["lpips_error"] = str(e)

    try:
        results["clip_similarity"] = compute_clip_similarity(edited_image, edit_prompt, device)
    except Exception as e:
        results["clip_similarity"] = None
        results["clip_error"] = str(e)

    try:
        results["ssim"] = compute_ssim(source_image, edited_image)
    except Exception as e:
        results["ssim"] = None
        results["ssim_error"] = str(e)

    return results


def evaluate_dataset(
    results_dir: str,
    metadata_path: str,
    device: str = "cpu",
) -> dict:
    """
    Run evaluation over a directory of edited images against a metadata JSON.
    Each entry in metadata should have: input_path, edited_path, edit_prompt.
    Returns aggregate mean scores.
    """
    import json
    from pathlib import Path
    from tqdm import tqdm

    results_dir = Path(results_dir)

    with open(metadata_path) as f:
        samples = json.load(f)

    all_lpips, all_clip, all_ssim = [], [], []

    for s in tqdm(samples, desc="Evaluating"):
        src = Image.open(s["input_path"]).convert("RGB")
        edited = Image.open(results_dir / s["output_filename"]).convert("RGB")
        m = evaluate_edit(src, edited, s["edit_prompt"], device)

        if m.get("lpips") is not None:
            all_lpips.append(m["lpips"])
        if m.get("clip_similarity") is not None:
            all_clip.append(m["clip_similarity"])
        if m.get("ssim") is not None:
            all_ssim.append(m["ssim"])

    return {
        "mean_lpips": float(np.mean(all_lpips)) if all_lpips else None,
        "mean_clip_similarity": float(np.mean(all_clip)) if all_clip else None,
        "mean_ssim": float(np.mean(all_ssim)) if all_ssim else None,
        "n_samples": len(samples),
    }
