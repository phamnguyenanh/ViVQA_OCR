"""PhoBERT text encoder wrapper for OCR-VQA questions."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from transformers import AutoModel


class TextEncoder(nn.Module):
    """PhoBERT encoder returning projected token-level representations."""

    def __init__(self, model_name: str = "vinai/phobert-base", out_dim: int = 512) -> None:
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = int(self.backbone.config.hidden_size)
        self.projector = nn.Linear(hidden_size, out_dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode tokenized question input.

        Args:
            input_ids: Question token ids [B, L_q].
            attention_mask: Question attention mask [B, L_q].

        Returns:
            Projected question hidden states [B, L_q, D].
        """
        assert input_ids.ndim == 2, f"Expected [B,L_q], got {tuple(input_ids.shape)}"
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state  # [B, L_q, H]
        projected = self.projector(hidden)  # [B, L_q, D]
        return projected

    def get_embedding_layer(self) -> nn.Embedding:
        """Return PhoBERT token embedding layer for OCR token embedding sharing."""
        return self.backbone.get_input_embeddings()


if __name__ == "__main__":
    model = TextEncoder()
    input_ids = torch.randint(0, 100, (2, 16))
    attention = torch.ones_like(input_ids)
    out = model(input_ids, attention)
    print("Output shape:", tuple(out.shape))
