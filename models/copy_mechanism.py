"""Dynamic OCR copy mechanism for decoder outputs."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class CopyMechanism(nn.Module):
    """Pointer-generator style OCR copy mechanism."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.p_copy_layer = nn.Linear(hidden_size, 1)

    def forward(
        self,
        decoder_hidden: torch.Tensor,
        vocab_logits: torch.Tensor,
        copy_scores: torch.Tensor,
        ocr_token_vocab_ids: torch.Tensor,
        unk_token_id: int,
        ocr_attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute merged generation and copy distributions.

        Args:
            decoder_hidden: Decoder hidden state [B, D].
            vocab_logits: Vocabulary logits [B, V].
            copy_scores: Attention scores over OCR tokens [B, O].
            ocr_token_vocab_ids: OCR token mapped vocab ids [B, O].
            unk_token_id: Unknown token id in answer vocabulary.
            ocr_attention_mask: Optional OCR token mask [B, O], True for valid tokens.

        Returns:
            final_probs: Final merged probability distribution [B, V].
            p_copy: Copy probability scalar per sample [B, 1].
            projected_copy: Copy distribution projected to vocabulary [B, V].
        """
        assert decoder_hidden.ndim == 2, f"Expected decoder_hidden [B,D], got {tuple(decoder_hidden.shape)}"
        assert vocab_logits.ndim == 2, f"Expected vocab_logits [B,V], got {tuple(vocab_logits.shape)}"
        assert copy_scores.ndim == 2, f"Expected copy_scores [B,O], got {tuple(copy_scores.shape)}"
        assert ocr_token_vocab_ids.ndim == 2, "Expected ocr_token_vocab_ids [B,O]"

        bsz, vocab_size = vocab_logits.shape
        _, num_ocr = copy_scores.shape
        assert ocr_token_vocab_ids.shape == (bsz, num_ocr), "OCR token id shape mismatch"

        p_copy = torch.sigmoid(self.p_copy_layer(decoder_hidden))  # [B, 1]
        p_gen = torch.softmax(vocab_logits, dim=-1)  # [B, V]

        if ocr_attention_mask is not None:
            masked_scores = copy_scores.masked_fill(~ocr_attention_mask.bool(), float("-inf"))
            all_masked = (~ocr_attention_mask.bool()).all(dim=1, keepdim=True)
            masked_scores = torch.where(all_masked, torch.zeros_like(masked_scores), masked_scores)
            p_copy_tokens = torch.softmax(masked_scores, dim=-1)  # [B, O]
        else:
            p_copy_tokens = torch.softmax(copy_scores, dim=-1)  # [B, O]

        clamped_ids = ocr_token_vocab_ids.clone()
        clamped_ids = torch.where(
            (clamped_ids < 0) | (clamped_ids >= vocab_size),
            torch.full_like(clamped_ids, int(unk_token_id)),
            clamped_ids,
        )

        projected_copy = torch.zeros((bsz, vocab_size), device=vocab_logits.device, dtype=vocab_logits.dtype)
        projected_copy.scatter_add_(dim=1, index=clamped_ids, src=p_copy_tokens.to(projected_copy.dtype))

        final_probs = (1.0 - p_copy) * p_gen + p_copy * projected_copy
        final_probs = final_probs / final_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        return final_probs, p_copy, projected_copy


if __name__ == "__main__":
    torch.manual_seed(42)
    layer = CopyMechanism(hidden_size=512)
    hidden = torch.randn(2, 512)
    vocab_logits = torch.randn(2, 100)
    copy_scores = torch.randn(2, 5)
    ocr_ids = torch.tensor([[10, 11, 10, 99, 3], [4, 4, 8, 12, 1]])
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)

    probs, p_copy, projected = layer(hidden, vocab_logits, copy_scores, ocr_ids, unk_token_id=3, ocr_attention_mask=mask)
    print("Final probs shape:", tuple(probs.shape))
    print("p_copy shape:", tuple(p_copy.shape))
    print("Projected copy shape:", tuple(projected.shape))
