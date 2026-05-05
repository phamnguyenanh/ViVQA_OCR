"""Transformer decoder with OCR-aware copy mechanism for Model A2."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from models.copy_mechanism import CopyMechanism


class OCRAwareTransformerDecoder(nn.Module):
    """Lightweight Transformer decoder with OCR copy integration."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 512,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.1,
        max_answer_len: int = 20,
        pad_token_id: int = 0,
        sos_token_id: int = 1,
        eos_token_id: int = 2,
        unk_token_id: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_answer_len = max_answer_len

        self.pad_token_id = pad_token_id
        self.sos_token_id = sos_token_id
        self.eos_token_id = eos_token_id
        self.unk_token_id = unk_token_id

        self.token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=pad_token_id)
        self.pos_embedding = nn.Embedding(max_answer_len + 4, hidden_size)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.vocab_head = nn.Linear(hidden_size, vocab_size)
        self.copy_query = nn.Linear(hidden_size, hidden_size)
        self.copy_mechanism = CopyMechanism(hidden_size=hidden_size)

    @staticmethod
    def _build_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
        mask = torch.triu(mask, diagonal=1)
        return mask

    def _decode_hidden(
        self,
        input_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_embedding(input_ids) + self.pos_embedding(positions)  # [B, T, D]

        tgt_mask = self._build_causal_mask(seq_len, device=device)
        tgt_padding_mask = input_ids.eq(self.pad_token_id)  # [B, T]

        hidden = self.decoder(
            tgt=x,
            memory=memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
        )
        return hidden  # [B, T, D]

    def _compute_copy_scores(
        self,
        hidden_state: torch.Tensor,
        ocr_features: torch.Tensor,
        ocr_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Compute dot-product copy scores over OCR positions.

        Args:
            hidden_state: Decoder hidden state [B, D].
            ocr_features: OCR features [B, O, D].
            ocr_mask: Optional mask [B, O].

        Returns:
            Copy score logits [B, O].
        """
        query = self.copy_query(hidden_state).unsqueeze(1)  # [B, 1, D]
        scores = torch.bmm(query, ocr_features.transpose(1, 2)).squeeze(1)  # [B, O]
        if ocr_mask is not None:
            scores = scores.masked_fill(~ocr_mask.bool(), float("-inf"))
            all_masked = (~ocr_mask.bool()).all(dim=1, keepdim=True)
            scores = torch.where(all_masked, torch.zeros_like(scores), scores)
        return scores

    def forward(
        self,
        memory: torch.Tensor,
        ocr_features: torch.Tensor,
        ocr_token_vocab_ids: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        memory_attention_mask: Optional[torch.Tensor] = None,
        ocr_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode answer with transformer + OCR copy mechanism."""
        if target_ids is None:
            return self.greedy_generate(
                memory=memory,
                ocr_features=ocr_features,
                ocr_token_vocab_ids=ocr_token_vocab_ids,
                memory_attention_mask=memory_attention_mask,
                ocr_mask=ocr_mask,
            )

        # Training mode predicts tokens 1..T-1 from input tokens 0..T-2.
        decoder_input = target_ids[:, :-1]  # [B, T-1]
        hidden = self._decode_hidden(
            input_ids=decoder_input,
            memory=memory,
            memory_key_padding_mask=memory_attention_mask,
        )  # [B, T-1, D]

        step_probs: List[torch.Tensor] = []
        step_copy: List[torch.Tensor] = []
        for t in range(hidden.size(1)):
            h_t = hidden[:, t, :]  # [B, D]
            vocab_logits = self.vocab_head(h_t)  # [B, V]
            copy_scores = self._compute_copy_scores(h_t, ocr_features, ocr_mask)  # [B, O]
            probs, _, projected_copy = self.copy_mechanism(
                decoder_hidden=h_t,
                vocab_logits=vocab_logits,
                copy_scores=copy_scores,
                ocr_token_vocab_ids=ocr_token_vocab_ids,
                unk_token_id=self.unk_token_id,
                ocr_attention_mask=ocr_mask,
            )
            step_probs.append(probs)
            step_copy.append(projected_copy)

        probs_tensor = torch.stack(step_probs, dim=1)  # [B, T-1, V]
        copy_tensor = torch.stack(step_copy, dim=1)  # [B, T-1, V]
        return {
            "probs": probs_tensor,
            "copy_projected": copy_tensor,
        }

    @torch.no_grad()
    def greedy_generate(
        self,
        memory: torch.Tensor,
        ocr_features: torch.Tensor,
        ocr_token_vocab_ids: torch.Tensor,
        memory_attention_mask: Optional[torch.Tensor] = None,
        ocr_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Greedy autoregressive generation for fast inference."""
        bsz = memory.size(0)
        device = memory.device

        tokens = torch.full((bsz, 1), self.sos_token_id, dtype=torch.long, device=device)  # [B, 1]
        finished = torch.zeros((bsz,), dtype=torch.bool, device=device)

        for _ in range(self.max_answer_len):
            hidden = self._decode_hidden(
                input_ids=tokens,
                memory=memory,
                memory_key_padding_mask=memory_attention_mask,
            )
            h_t = hidden[:, -1, :]  # [B, D]
            vocab_logits = self.vocab_head(h_t)  # [B, V]
            copy_scores = self._compute_copy_scores(h_t, ocr_features, ocr_mask)  # [B, O]
            probs, _, _ = self.copy_mechanism(
                decoder_hidden=h_t,
                vocab_logits=vocab_logits,
                copy_scores=copy_scores,
                ocr_token_vocab_ids=ocr_token_vocab_ids,
                unk_token_id=self.unk_token_id,
                ocr_attention_mask=ocr_mask,
            )
            next_token = probs.argmax(dim=-1)
            next_token = torch.where(finished, torch.full_like(next_token, self.pad_token_id), next_token)
            tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1)
            finished = finished | (next_token == self.eos_token_id)
            if finished.all():
                break

        return {"tokens": tokens}


if __name__ == "__main__":
    torch.manual_seed(42)
    decoder = OCRAwareTransformerDecoder(vocab_size=300)

    bsz = 2
    memory = torch.randn(bsz, 220, 512)
    ocr = torch.randn(bsz, 20, 512)
    ocr_ids = torch.randint(0, 300, (bsz, 20))
    targets = torch.randint(0, 300, (bsz, 12))
    targets[:, 0] = decoder.sos_token_id

    out = decoder(memory=memory, ocr_features=ocr, ocr_token_vocab_ids=ocr_ids, target_ids=targets)
    print("Training probs shape:", tuple(out["probs"].shape))

    gen = decoder.greedy_generate(memory=memory, ocr_features=ocr, ocr_token_vocab_ids=ocr_ids)
    print("Generated token shape:", tuple(gen["tokens"].shape))
