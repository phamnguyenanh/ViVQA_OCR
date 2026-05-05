"""ConvNeXt-Tiny visual encoder wrapper for OCR-VQA."""

from __future__ import annotations

from typing import Tuple

import timm
import torch
import torch.nn as nn


class VisualEncoder(nn.Module):
    """ConvNeXt-Tiny feature extractor returning projected spatial tokens."""

    def __init__(self, backbone: str = "convnext_tiny", pretrained: bool = True, out_dim: int = 512) -> None:
        super().__init__()
        self.feature_extractor = timm.create_model(
            backbone,
            pretrained=pretrained,
            features_only=True,
            out_indices=(3,),
        )
        self.raw_feature_dim = 768
        self.projector = nn.Linear(self.raw_feature_dim, out_dim)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract projected spatial features.

        Args:
            images: Tensor of shape [B, 3, H, W].

        Returns:
            token_features: Projected tokens [B, N_v, D].
            spatial_map: Raw spatial map [B, C, H', W'].
        """
        assert images.ndim == 4, f"Expected [B,3,H,W], got {tuple(images.shape)}"
        fmap_list = self.feature_extractor(images)
        spatial_map = fmap_list[0]  # [B, 768, H', W']
        assert spatial_map.ndim == 4, f"Expected 4D feature map, got {tuple(spatial_map.shape)}"

        bsz, channels, h_out, w_out = spatial_map.shape
        assert channels == self.raw_feature_dim, (
            f"Unexpected channel size: expected {self.raw_feature_dim}, got {channels}"
        )

        tokens = spatial_map.flatten(2).transpose(1, 2)  # [B, H'*W', 768]
        token_features = self.projector(tokens)  # [B, H'*W', D]
        return token_features, spatial_map


if __name__ == "__main__":
    model = VisualEncoder()
    x = torch.randn(2, 3, 512, 512)
    tokens, fmap = model(x)
    print("Token features:", tuple(tokens.shape))
    print("Spatial map:", tuple(fmap.shape))
