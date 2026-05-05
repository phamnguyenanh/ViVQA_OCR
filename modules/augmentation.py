"""Minimal augmentation utilities for OCR-VQA training."""

from __future__ import annotations

import random
from typing import List

from PIL import Image
from torchvision import transforms


VI_STOPWORDS = {"là", "của", "trong", "có", "và", "với", "này", "đó", "được"}


def augment_question(question: str, prob: float = 0.3) -> str:
    """Rule-based question augmentation by swapping adjacent non-stopword tokens.

    Args:
        question: Input question string.
        prob: Probability of applying augmentation.

    Returns:
        Augmented or original question.
    """
    tokens = question.strip().split()
    if len(tokens) < 4 or random.random() > prob:
        return question

    candidate_indices: List[int] = []
    for i in range(len(tokens) - 1):
        t1 = tokens[i].lower()
        t2 = tokens[i + 1].lower()
        if t1 not in VI_STOPWORDS and t2 not in VI_STOPWORDS:
            candidate_indices.append(i)

    if not candidate_indices:
        return question

    idx = random.choice(candidate_indices)
    tokens[idx], tokens[idx + 1] = tokens[idx + 1], tokens[idx]
    return " ".join(tokens)


def get_image_augmentation_pipeline(
    brightness: float = 0.2,
    contrast: float = 0.2,
    saturation: float = 0.1,
    crop_scale: tuple[float, float] = (0.85, 1.0),
    output_size: int = 512,
) -> transforms.Compose:
    """Build image augmentation pipeline for training.

    Horizontal flip is intentionally omitted for text-rich images.
    """
    return transforms.Compose(
        [
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=brightness,
                        contrast=contrast,
                        saturation=saturation,
                    )
                ],
                p=0.5,
            ),
            transforms.RandomApply(
                [
                    transforms.RandomResizedCrop(
                        output_size,
                        scale=crop_scale,
                        ratio=(0.9, 1.1),
                        interpolation=transforms.InterpolationMode.BILINEAR,
                    )
                ],
                p=0.5,
            ),
        ]
    )


def augment_image(image: Image.Image, pipeline: transforms.Compose) -> Image.Image:
    """Apply configured augmentation pipeline to a PIL image."""
    return pipeline(image)


if __name__ == "__main__":
    q = "Địa chỉ của cửa hàng này là gì"
    for _ in range(5):
        print("Original:", q)
        print("Augmented:", augment_question(q))
