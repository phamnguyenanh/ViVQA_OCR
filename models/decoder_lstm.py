"""Attention LSTM decoder with OCR copy mechanism for Model A1."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from models.copy_mechanism import CopyMechanism


class AdditiveAttention(nn.Module):
    """Bahdanau-style additive attention."""

    def __init__(self, query_dim: int, key_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.query_proj = nn.Linear(query_dim, hidden_dim)
        self.key_proj = nn.Linear(key_dim, hidden_dim)
        self.energy = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        query: torch.Tensor,
        keys: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attend keys using query.

        Args:
            query: Query tensor [B, D_q].
            keys: Key/value tensor [B, N, D_k].
            mask: Optional mask [B, N], True for valid positions.

        Returns:
            context: Attention context [B, D_k].
            weights: Attention weights [B, N].
        """
        bsz, n_tokens, _ = keys.shape
        q = self.query_proj(query).unsqueeze(1)  # [B, 1, H]
        k = self.key_proj(keys)  # [B, N, H]
        score = self.energy(torch.tanh(q + k)).squeeze(-1)  # [B, N]

        if mask is not None:
            score = score.masked_fill(~mask.bool(), float("-inf"))
            all_masked = (~mask.bool()).all(dim=1, keepdim=True)
            score = torch.where(all_masked, torch.zeros_like(score), score)

        weights = torch.softmax(score, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), keys).squeeze(1)  # [B, D_k]
        return context, weights


class AttentionLSTMDecoder(nn.Module):
    """Two-layer LSTM decoder with visual/question attention and OCR copy."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 512,
        num_layers: int = 2,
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
        self.visual_attn = AdditiveAttention(hidden_size, hidden_size, hidden_size)
        self.question_attn = AdditiveAttention(hidden_size, hidden_size, hidden_size)
        self.ocr_attn = AdditiveAttention(hidden_size, hidden_size, hidden_size)

        self.lstm = nn.LSTM(
            input_size=hidden_size * 3,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.vocab_head = nn.Linear(hidden_size, vocab_size)
        self.copy_mechanism = CopyMechanism(hidden_size=hidden_size)

    def _init_state(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = torch.zeros(self.lstm.num_layers, batch_size, self.hidden_size, device=device)
        c0 = torch.zeros(self.lstm.num_layers, batch_size, self.hidden_size, device=device)
        return h0, c0

    def step(
        self,
        input_token_ids: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
        fused_visual: torch.Tensor,
        fused_question: torch.Tensor,
        ocr_features: torch.Tensor,
        ocr_token_vocab_ids: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
        question_mask: Optional[torch.Tensor] = None,
        ocr_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Dict[str, torch.Tensor]]:
        """Run one autoregressive decoding step.

        Args:
            input_token_ids: Previous tokens [B].
            state: LSTM hidden state tuple.
            fused_visual: Fused visual features [B, N_v, D].
            fused_question: Fused question features [B, L_q, D].
            ocr_features: OCR feature sequence [B, O, D].
            ocr_token_vocab_ids: OCR token mapped vocab ids [B, O].
            visual_mask: Optional valid visual mask [B, N_v].
            question_mask: Optional valid question mask [B, L_q].
            ocr_mask: Optional valid OCR mask [B, O].

        Returns:
            final_probs: Final output probs [B, V].
            new_state: Updated LSTM state.
            aux: Auxiliary tensors for analysis.
        """
        emb = self.token_embedding(input_token_ids)  # [B, D]
        h_last = state[0][-1]  # [B, D]

        v_ctx, v_att = self.visual_attn(h_last, fused_visual, mask=visual_mask)
        q_ctx, q_att = self.question_attn(h_last, fused_question, mask=question_mask)

        lstm_in = torch.cat([emb, v_ctx, q_ctx], dim=-1).unsqueeze(1)  # [B, 1, 3D]
        lstm_out, new_state = self.lstm(lstm_in, state)
        hidden = self.dropout(lstm_out.squeeze(1))  # [B, D]

        vocab_logits = self.vocab_head(hidden)  # [B, V]
        _, ocr_att = self.ocr_attn(hidden, ocr_features, mask=ocr_mask)

        final_probs, p_copy, projected_copy = self.copy_mechanism(
            decoder_hidden=hidden,
            vocab_logits=vocab_logits,
            copy_scores=torch.log(ocr_att.clamp_min(1e-8)),
            ocr_token_vocab_ids=ocr_token_vocab_ids,
            unk_token_id=self.unk_token_id,
            ocr_attention_mask=ocr_mask,
        )

        aux = {
            "vocab_logits": vocab_logits,
            "ocr_attention": ocr_att,
            "visual_attention": v_att,
            "question_attention": q_att,
            "p_copy": p_copy,
            "projected_copy": projected_copy,
        }
        return final_probs, new_state, aux

    def forward(
        self,
        fused_visual: torch.Tensor,
        fused_question: torch.Tensor,
        ocr_features: torch.Tensor,
        ocr_token_vocab_ids: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 1.0,
        visual_mask: Optional[torch.Tensor] = None,
        question_mask: Optional[torch.Tensor] = None,
        ocr_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode answer sequence.

        If target_ids is provided, this runs training-mode autoregressive decoding.
        Otherwise, greedy decoding is used.
        """
        bsz = fused_visual.size(0)
        device = fused_visual.device
        state = self._init_state(batch_size=bsz, device=device)

        if target_ids is None:
            return self.greedy_generate(
                fused_visual=fused_visual,
                fused_question=fused_question,
                ocr_features=ocr_features,
                ocr_token_vocab_ids=ocr_token_vocab_ids,
                visual_mask=visual_mask,
                question_mask=question_mask,
                ocr_mask=ocr_mask,
            )

        seq_len = target_ids.size(1)
        steps = seq_len - 1
        outputs: List[torch.Tensor] = []
        ocr_attentions: List[torch.Tensor] = []
        input_tokens = target_ids[:, 0]  # [B]

        for t in range(steps):
            probs, state, aux = self.step(
                input_token_ids=input_tokens,
                state=state,
                fused_visual=fused_visual,
                fused_question=fused_question,
                ocr_features=ocr_features,
                ocr_token_vocab_ids=ocr_token_vocab_ids,
                visual_mask=visual_mask,
                question_mask=question_mask,
                ocr_mask=ocr_mask,
            )
            outputs.append(probs)
            ocr_attentions.append(aux["ocr_attention"])

            use_teacher = torch.rand(1).item() < teacher_forcing_ratio
            next_token = target_ids[:, t + 1] if use_teacher else probs.argmax(dim=-1)
            input_tokens = next_token

        probs_seq = torch.stack(outputs, dim=1)  # [B, T-1, V]
        ocr_att_seq = torch.stack(ocr_attentions, dim=1)  # [B, T-1, O]
        return {
            "probs": probs_seq,
            "ocr_attention": ocr_att_seq,
        }

    @torch.no_grad()
    def greedy_generate(
        self,
        fused_visual: torch.Tensor,
        fused_question: torch.Tensor,
        ocr_features: torch.Tensor,
        ocr_token_vocab_ids: torch.Tensor,
        visual_mask: Optional[torch.Tensor] = None,
        question_mask: Optional[torch.Tensor] = None,
        ocr_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Greedy generation used for fast debugging and beam_size=1 inference."""
        bsz = fused_visual.size(0)
        device = fused_visual.device
        state = self._init_state(batch_size=bsz, device=device)

        tokens = torch.full((bsz, 1), self.sos_token_id, device=device, dtype=torch.long)  # [B, 1]
        finished = torch.zeros(bsz, dtype=torch.bool, device=device)
        ocr_attentions: List[torch.Tensor] = []

        for _ in range(self.max_answer_len):
            probs, state, aux = self.step(
                input_token_ids=tokens[:, -1],
                state=state,
                fused_visual=fused_visual,
                fused_question=fused_question,
                ocr_features=ocr_features,
                ocr_token_vocab_ids=ocr_token_vocab_ids,
                visual_mask=visual_mask,
                question_mask=question_mask,
                ocr_mask=ocr_mask,
            )
            next_token = probs.argmax(dim=-1)
            next_token = torch.where(finished, torch.full_like(next_token, self.pad_token_id), next_token)
            tokens = torch.cat([tokens, next_token.unsqueeze(1)], dim=1)
            ocr_attentions.append(aux["ocr_attention"])
            finished = finished | (next_token == self.eos_token_id)
            if finished.all():
                break

        ocr_att_seq = torch.stack(ocr_attentions, dim=1) if ocr_attentions else torch.empty(0, device=device)
        return {
            "tokens": tokens,
            "ocr_attention": ocr_att_seq,
        }


if __name__ == "__main__":
    torch.manual_seed(42)
    decoder = AttentionLSTMDecoder(vocab_size=200)

    bsz = 2
    fused_visual = torch.randn(bsz, 196, 512)
    fused_question = torch.randn(bsz, 24, 512)
    ocr_features = torch.randn(bsz, 20, 512)
    ocr_ids = torch.randint(0, 200, (bsz, 20))
    target_ids = torch.randint(0, 200, (bsz, 12))
    target_ids[:, 0] = decoder.sos_token_id

    out = decoder(
        fused_visual=fused_visual,
        fused_question=fused_question,
        ocr_features=ocr_features,
        ocr_token_vocab_ids=ocr_ids,
        target_ids=target_ids,
        teacher_forcing_ratio=1.0,
    )
    print("Training probs shape:", tuple(out["probs"].shape))

    gen = decoder.greedy_generate(
        fused_visual=fused_visual,
        fused_question=fused_question,
        ocr_features=ocr_features,
        ocr_token_vocab_ids=ocr_ids,
    )
    print("Generated token shape:", tuple(gen["tokens"].shape))
