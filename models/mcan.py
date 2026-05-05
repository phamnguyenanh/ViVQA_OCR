"""MCAN-style multimodal co-attention layers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class AddNorm(nn.Module):
    """Residual connection followed by layer normalization."""

    def __init__(self, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.norm(residual + self.dropout(x))


class MultiHeadAttentionBlock(nn.Module):
    """Multi-head attention block with residual path."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.add_norm = AddNorm(hidden_size, dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_weights = self.attn(
            query=query,
            key=key,
            value=value,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=False,
        )
        out = self.add_norm(attn_out, residual=query)
        return out, attn_weights if need_weights else None


class PositionwiseFFN(nn.Module):
    """Feed-forward sublayer."""

    def __init__(self, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
        )
        self.add_norm = AddNorm(hidden_size, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.add_norm(self.ffn(x), residual=x)


class MCALayer(nn.Module):
    """Single MCA layer with symmetric self/guided attention."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.v_self = MultiHeadAttentionBlock(hidden_size, num_heads, dropout)
        self.v_guided = MultiHeadAttentionBlock(hidden_size, num_heads, dropout)
        self.q_self = MultiHeadAttentionBlock(hidden_size, num_heads, dropout)
        self.q_guided = MultiHeadAttentionBlock(hidden_size, num_heads, dropout)

        self.v_ffn = PositionwiseFFN(hidden_size, dropout)
        self.q_ffn = PositionwiseFFN(hidden_size, dropout)

    def forward(
        self,
        visual: torch.Tensor,
        question: torch.Tensor,
        visual_padding_mask: Optional[torch.Tensor] = None,
        question_padding_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        v, w_v_self = self.v_self(
            query=visual,
            key=visual,
            value=visual,
            key_padding_mask=visual_padding_mask,
            need_weights=return_attention,
        )
        v, w_v_guided = self.v_guided(
            query=v,
            key=question,
            value=question,
            key_padding_mask=question_padding_mask,
            need_weights=return_attention,
        )
        q, w_q_self = self.q_self(
            query=question,
            key=question,
            value=question,
            key_padding_mask=question_padding_mask,
            need_weights=return_attention,
        )
        q, w_q_guided = self.q_guided(
            query=q,
            key=v,
            value=v,
            key_padding_mask=visual_padding_mask,
            need_weights=return_attention,
        )

        v = self.v_ffn(v)
        q = self.q_ffn(q)

        weights: Dict[str, torch.Tensor] = {}
        if return_attention:
            if w_v_self is not None:
                weights["v_self"] = w_v_self
            if w_v_guided is not None:
                weights["v_guided"] = w_v_guided
            if w_q_self is not None:
                weights["q_self"] = w_q_self
            if w_q_guided is not None:
                weights["q_guided"] = w_q_guided

        return v, q, weights


class MCANFusion(nn.Module):
    """Stacked MCA layers with pooled multimodal fusion output."""

    def __init__(self, num_layers: int = 4, num_heads: int = 8, hidden_size: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [MCALayer(hidden_size=hidden_size, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.pool_proj = nn.Linear(hidden_size * 2, hidden_size)

    def forward(
        self,
        visual_feats: torch.Tensor,
        question_feats: torch.Tensor,
        visual_attention_mask: Optional[torch.Tensor] = None,
        question_attention_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run MCAN fusion.

        Args:
            visual_feats: Visual tokens [B, N_v, D].
            question_feats: Question tokens [B, L_q, D].
            visual_attention_mask: Optional valid-token mask [B, N_v].
            question_attention_mask: Optional valid-token mask [B, L_q].
            return_attention: Whether to return layer attention maps.

        Returns:
            Dictionary containing pooled and unpooled fused representations.
        """
        assert visual_feats.ndim == 3, f"Expected visual [B,N_v,D], got {tuple(visual_feats.shape)}"
        assert question_feats.ndim == 3, f"Expected question [B,L_q,D], got {tuple(question_feats.shape)}"

        # MultiheadAttention key_padding_mask expects True for padding positions.
        v_kpm = None
        q_kpm = None
        if visual_attention_mask is not None:
            v_kpm = ~visual_attention_mask.bool()
        if question_attention_mask is not None:
            q_kpm = ~question_attention_mask.bool()

        attention_maps: Dict[str, torch.Tensor] = {}
        v = visual_feats
        q = question_feats
        for idx, layer in enumerate(self.layers):
            v, q, layer_weights = layer(
                v,
                q,
                visual_padding_mask=v_kpm,
                question_padding_mask=q_kpm,
                return_attention=return_attention,
            )
            if return_attention:
                for name, tensor in layer_weights.items():
                    attention_maps[f"layer_{idx}.{name}"] = tensor

        v_pool = v.mean(dim=1)  # [B, D]
        q_pool = q.mean(dim=1)  # [B, D]
        fused = self.pool_proj(torch.cat([v_pool, q_pool], dim=-1))  # [B, D]

        return {
            "fused_pooled": fused,
            "fused_visual": v,
            "fused_question": q,
            "attention_maps": attention_maps,
        }


if __name__ == "__main__":
    mcan = MCANFusion(num_layers=2, num_heads=8, hidden_size=512)
    v = torch.randn(2, 196, 512)
    q = torch.randn(2, 32, 512)
    out = mcan(v, q, return_attention=True)
    print("Fused pooled:", tuple(out["fused_pooled"].shape))
    print("Fused visual:", tuple(out["fused_visual"].shape))
    print("Fused question:", tuple(out["fused_question"].shape))
    print("Attention keys:", list(out["attention_maps"].keys())[:2])
