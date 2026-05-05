"""Visualization utilities for OCR-VQA analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw


def visualize_ocr(image_path: str, ocr_tokens: Sequence[Dict[str, Any]], output_path: str) -> None:
    """Draw OCR bounding boxes with text and confidence labels."""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    width, height = img.size
    for token in ocr_tokens:
        text = str(token.get("text", ""))
        conf = float(token.get("confidence", 0.0))
        bbox = token.get("bbox", [0, 0, 0, 0])
        if len(bbox) != 4:
            continue

        x1, y1, x2, y2 = bbox
        if max(bbox) <= 1.0:
            x1, x2 = x1 * width, x2 * width
            y1, y2 = y1 * height, y2 * height

        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1, max(0, y1 - 12)), f"{text} ({conf:.2f})", fill="yellow")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)


def visualize_attention(image: Any, attention_weights: np.ndarray, output_path: str) -> None:
    """Overlay attention heatmap on image."""
    if isinstance(image, str):
        img = np.array(Image.open(image).convert("RGB"))
    elif isinstance(image, Image.Image):
        img = np.array(image.convert("RGB"))
    else:
        img = np.array(image)

    heat = attention_weights.astype(np.float32)
    if heat.ndim > 2:
        heat = heat.mean(axis=0)
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img)
    ax.imshow(heat, cmap="jet", alpha=0.35, interpolation="bilinear")
    ax.axis("off")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close(fig)


def build_failure_gallery(
    predictions: Sequence[Dict[str, Any]],
    images: Dict[str, str],
    num_samples: int,
    output_path: str,
) -> None:
    """Build multi-panel gallery of worst predictions by ANLS."""
    worst = sorted(predictions, key=lambda x: float(x.get("anls", 0.0)))[:num_samples]
    if not worst:
        return

    cols = 4
    rows = int(np.ceil(len(worst) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    axes = np.array(axes).reshape(-1)

    for idx, sample in enumerate(worst):
        ax = axes[idx]
        image_id = str(sample.get("image_id", ""))
        image_path = sample.get("image_path") or images.get(image_id, "")
        if image_path and Path(image_path).exists():
            img = Image.open(image_path).convert("RGB")
            ax.imshow(img)
        ax.axis("off")
        title = (
            f"ANLS: {float(sample.get('anls', 0.0)):.3f}\n"
            f"Q: {sample.get('question', '')}\n"
            f"GT: {sample.get('ground_truth', '')}\n"
            f"PR: {sample.get('prediction', '')}"
        )
        ax.set_title(title, fontsize=8)

    for ax in axes[len(worst) :]:
        ax.axis("off")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close(fig)


def plot_score_distribution(anls_scores: Sequence[float], model_name: str, output_path: str) -> None:
    """Plot histogram of ANLS scores."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(anls_scores, bins=20, color="#2a9d8f", edgecolor="black")
    ax.set_title(f"ANLS Distribution - {model_name}")
    ax.set_xlabel("ANLS")
    ax.set_ylabel("Count")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close(fig)


def plot_latency_comparison(latency_dict: Dict[str, float], output_path: str) -> None:
    """Plot average inference latency comparison across model variants."""
    names = list(latency_dict.keys())
    values = [float(latency_dict[k]) for k in names]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, values, color="#264653")
    ax.set_title("Average Inference Latency per Sample")
    ax.set_ylabel("Seconds")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    print("Visualization module smoke test loaded.")
