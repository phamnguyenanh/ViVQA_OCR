"""Image preprocessing utilities for OCR-VQA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


@dataclass
class PreprocessorConfig:
    """Preprocessing configuration container."""

    image_size: int = 512
    keep_aspect_ratio: bool = True
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def resize_and_pad(image: Image.Image, target_size: int, keep_aspect_ratio: bool = True) -> Image.Image:
    """Resize an image and zero-pad to a square canvas.

    Args:
        image: Input PIL image.
        target_size: Target square size.
        keep_aspect_ratio: Whether to preserve input aspect ratio.

    Returns:
        Padded square PIL image.
    """
    if not keep_aspect_ratio:
        return image.resize((target_size, target_size), resample=Image.BILINEAR)

    width, height = image.size
    scale = target_size / max(width, height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))

    resized = image.resize((new_w, new_h), resample=Image.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), color=(0, 0, 0))
    offset_x = (target_size - new_w) // 2
    offset_y = (target_size - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


class DirectionAPreprocessor:
    """Preprocessor for Direction A models (ConvNeXt-based)."""

    def __init__(self, cfg: Dict[str, Any], is_train: bool = False) -> None:
        p_cfg = cfg["preprocessing"]
        self.image_size = int(p_cfg["image_size"])
        self.keep_aspect_ratio = bool(p_cfg["keep_aspect_ratio"])
        self.mean = tuple(float(v) for v in p_cfg["mean"])
        self.std = tuple(float(v) for v in p_cfg["std"])

        aug_cfg = p_cfg.get("augmentation", {})
        color_jitter_cfg = aug_cfg.get("color_jitter", {})
        random_crop_scale = aug_cfg.get("random_crop_scale", [0.85, 1.0])
        self.augmentation_enabled = bool(is_train and aug_cfg.get("enabled", False))
        self.horizontal_flip = bool(aug_cfg.get("horizontal_flip", False))
        if self.horizontal_flip:
            raise ValueError("horizontal_flip must remain false for text-rich Vietnamese OCR-VQA images")

        train_aug = [
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=float(color_jitter_cfg.get("brightness", 0.2)),
                        contrast=float(color_jitter_cfg.get("contrast", 0.2)),
                        saturation=float(color_jitter_cfg.get("saturation", 0.1)),
                    )
                ],
                p=0.5,
            ),
            transforms.RandomApply(
                [
                    transforms.RandomResizedCrop(
                        size=self.image_size,
                        scale=(float(random_crop_scale[0]), float(random_crop_scale[1])),
                        ratio=(0.9, 1.1),
                        interpolation=transforms.InterpolationMode.BILINEAR,
                    )
                ],
                p=0.5,
            ),
        ]

        self.to_tensor_norm = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=self.mean, std=self.std),
            ]
        )
        self.train_aug = transforms.Compose(train_aug)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        base = resize_and_pad(image, target_size=self.image_size, keep_aspect_ratio=self.keep_aspect_ratio)
        if self.augmentation_enabled:
            base = self.train_aug(base)
        image_tensor = self.to_tensor_norm(base)  # [3, H, W]
        return image_tensor


def direction_b_passthrough(image: Image.Image) -> Image.Image:
    """Pass-through placeholder for Qwen2-VL processor preprocessing."""
    return image


def save_preprocessed_preview(tensor: torch.Tensor, output_path: str) -> None:
    """Save preprocessed tensor as an image for quick debugging.

    Args:
        tensor: Image tensor of shape [3, H, W].
        output_path: Destination image path.
    """
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D image tensor [C,H,W], got shape {tuple(tensor.shape)}")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # De-normalize using ImageNet statistics for visualization.
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype).view(3, 1, 1)
    vis = (tensor * std + mean).clamp(0.0, 1.0)
    vis_np = (vis.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    Image.fromarray(vis_np).save(out_path)


if __name__ == "__main__":
    sample_path = Path("dataset/images")
    image_files = list(sample_path.glob("*")) if sample_path.exists() else []
    if image_files:
        img = Image.open(image_files[0]).convert("RGB")
        cfg = {
            "preprocessing": {
                "image_size": 512,
                "keep_aspect_ratio": True,
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "augmentation": {
                    "enabled": True,
                    "horizontal_flip": False,
                    "color_jitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.1},
                    "random_crop_scale": [0.85, 1.0],
                },
            }
        }
        pre = DirectionAPreprocessor(cfg, is_train=True)
        out = pre(img)
        print("Smoke tensor shape:", tuple(out.shape))
        save_preprocessed_preview(out, "visualizations/preprocessor_smoke.png")
    else:
        print("No images found for preprocessor smoke test.")
