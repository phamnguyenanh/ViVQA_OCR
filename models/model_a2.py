"""Model A2 assembly: ConvNeXt + PhoBERT + MCAN + Transformer decoder."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from models.decoder_transformer import OCRAwareTransformerDecoder
from models.mcan import MCANFusion
from models.model_a1 import OCRTokenEmbedder
from models.text_encoder import TextEncoder
from models.visual_encoder import VisualEncoder


class ModelA2(nn.Module):
    """Direction A2 model definition."""

    def __init__(self, config: Dict[str, Any], vocab_size: int, answer_special_ids: Dict[str, int]) -> None:
        super().__init__()
        model_cfg = config["model"]
        hidden_size = int(model_cfg["mcan"]["hidden_size"])

        self.visual_encoder = VisualEncoder(
            backbone=model_cfg["visual_encoder"]["backbone"],
            pretrained=bool(model_cfg["visual_encoder"]["pretrained"]),
            out_dim=hidden_size,
        )
        self.text_encoder = TextEncoder(
            model_name=model_cfg["text_encoder"]["model_name"],
            out_dim=hidden_size,
        )
        self.ocr_embedder = OCRTokenEmbedder(text_encoder=self.text_encoder, out_dim=hidden_size)

        self.mcan = MCANFusion(
            num_layers=int(model_cfg["mcan"]["num_layers"]),
            num_heads=int(model_cfg["mcan"]["num_heads"]),
            hidden_size=hidden_size,
            dropout=float(model_cfg["mcan"]["dropout"]),
        )

        self.decoder = OCRAwareTransformerDecoder(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_layers=int(model_cfg["decoder"]["num_layers"]),
            num_heads=int(model_cfg["decoder"]["num_heads"]),
            dropout=float(model_cfg["decoder"]["dropout"]),
            max_answer_len=int(model_cfg["decoder"]["max_answer_len"]),
            pad_token_id=int(answer_special_ids["pad_id"]),
            sos_token_id=int(answer_special_ids["sos_id"]),
            eos_token_id=int(answer_special_ids["eos_id"]),
            unk_token_id=int(answer_special_ids["unk_id"]),
        )
        self.unk_id = int(answer_special_ids["unk_id"])

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        target_ids: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        **kwargs: Any,
    ) -> Dict[str, torch.Tensor]:
        images = batch["image"]
        q_ids = batch["question_input_ids"]
        q_mask = batch["question_attention_mask"].bool()

        ocr_text_ids = batch["ocr_text_ids"]
        ocr_bboxes = batch["ocr_bboxes"]
        ocr_mask = batch["ocr_attention_mask"].bool()

        # [B, N_v, 512]
        visual_tokens, _ = self.visual_encoder(images)
        # [B, L_q, 512]
        question_tokens = self.text_encoder(q_ids, q_mask.long())
        # [B, O, 512]
        ocr_features = self.ocr_embedder(ocr_text_ids, ocr_bboxes)

        fusion_out = self.mcan(
            visual_feats=visual_tokens,
            question_feats=question_tokens,
            question_attention_mask=q_mask,
            return_attention=return_attention,
        )

        fused_visual = fusion_out["fused_visual"]  # [B, N_v, 512]
        fused_question = fusion_out["fused_question"]  # [B, L_q, 512]

        memory = torch.cat([fused_visual, fused_question], dim=1)  # [B, N_v + L_q, 512]
        visual_mask = torch.ones(
            (fused_visual.size(0), fused_visual.size(1)),
            device=fused_visual.device,
            dtype=torch.bool,
        )
        memory_mask = torch.cat([visual_mask, q_mask], dim=1)  # [B, N_v + L_q]
        memory_kpm = ~memory_mask

        ocr_token_vocab_ids = batch.get("ocr_token_vocab_ids")
        if ocr_token_vocab_ids is None:
            ocr_token_vocab_ids = torch.full_like(ocr_text_ids, self.unk_id)

        decoder_out = self.decoder(
            memory=memory,
            ocr_features=ocr_features,
            ocr_token_vocab_ids=ocr_token_vocab_ids,
            target_ids=target_ids,
            memory_attention_mask=memory_kpm,
            ocr_mask=ocr_mask,
        )

        output = {
            "decoder": decoder_out,
            "fused_pooled": fusion_out["fused_pooled"],
        }
        if return_attention:
            output["attention_maps"] = fusion_out["attention_maps"]
        return output


if __name__ == "__main__":
    cfg = {
        "model": {
            "visual_encoder": {"backbone": "convnext_tiny", "pretrained": False},
            "text_encoder": {"model_name": "vinai/phobert-base"},
            "mcan": {"num_layers": 2, "num_heads": 8, "hidden_size": 512, "dropout": 0.1},
            "decoder": {"num_layers": 2, "num_heads": 8, "dropout": 0.1, "max_answer_len": 20},
        }
    }
    special_ids = {"pad_id": 0, "sos_id": 1, "eos_id": 2, "unk_id": 3}
    model = ModelA2(config=cfg, vocab_size=1000, answer_special_ids=special_ids)

    batch = {
        "image": torch.randn(2, 3, 512, 512),
        "question_input_ids": torch.randint(0, 100, (2, 20)),
        "question_attention_mask": torch.ones(2, 20, dtype=torch.long),
        "ocr_text_ids": torch.randint(0, 100, (2, 20)),
        "ocr_bboxes": torch.rand(2, 20, 4),
        "ocr_attention_mask": torch.ones(2, 20, dtype=torch.bool),
        "ocr_token_vocab_ids": torch.randint(0, 1000, (2, 20)),
    }
    target_ids = torch.randint(0, 1000, (2, 12))
    target_ids[:, 0] = 1

    out = model(batch, target_ids=target_ids, return_attention=True)
    print("Decoder probs shape:", tuple(out["decoder"]["probs"].shape))
    print("Pooled shape:", tuple(out["fused_pooled"].shape))
