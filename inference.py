"""Inference utilities and CLI for OCR-VQA models."""

from __future__ import annotations

import argparse
from typing import Any, Dict, List, Optional

from PIL import Image

from models.model_b_qlora import ModelBQLoRA
from models.model_b_zeroshot import ModelBZeroShot
from modules.config_loader import load_configs, render_config, set_global_seed, to_plain_dict
from modules.logger import get_default_log_path, setup_logger
from modules.runtime_utils import resolve_config_paths


class InferenceEngine:
    """Unified inference entry point for B1/B2 variants."""

    def __init__(self, cfg: Dict[str, Any], logger: Any, adapter_path: Optional[str] = None) -> None:
        self.cfg = cfg
        self.logger = logger
        self.adapter_path = adapter_path

    def infer_b1(self, image: Image.Image, question: str, ocr_tokens: List[str]) -> str:
        model = ModelBZeroShot(model_name=self.cfg["model"]["model_name_or_path"])
        result = model.predict(image=image, question=question, ocr_tokens=ocr_tokens)
        return result.prediction

    def infer_b2(self, image: Image.Image, question: str, ocr_tokens: List[str]) -> str:
        if not self.adapter_path:
            raise ValueError("adapter_path is required for B2/B2_DPO inference")
        model = ModelBQLoRA(
            model_name=self.cfg["model"]["model_name_or_path"],
            lora_cfg=self.cfg["model"].get("lora", {}),
            quant_cfg=self.cfg["model"].get("quantization", {}),
            gradient_checkpointing=False,
            device_map="auto",
            adapter_path=self.adapter_path,
            train_mode=False,
        )
        result = model.generate(image=image, question=question, ocr_tokens=ocr_tokens)
        return result["prediction"]


def run_inference(
    config_paths: List[str],
    model_variant: str,
    image_path: str,
    question: str,
    adapter_path: Optional[str],
    ocr_tokens: Optional[List[str]],
) -> None:
    cfg = load_configs(
        config_paths,
        required_fields=["model.model_name_or_path"],
        seed_key_candidates=["training.seed"],
    )
    cfg_dict: Dict[str, Any] = resolve_config_paths(to_plain_dict(cfg))
    if "training" not in cfg_dict or "seed" not in cfg_dict.get("training", {}):
        set_global_seed(42)

    logger = setup_logger("inference", get_default_log_path("inference"))
    logger.info("Config:\n%s", render_config(cfg))

    engine = InferenceEngine(cfg_dict, logger, adapter_path=adapter_path)

    image = Image.open(image_path).convert("RGB")
    ocr_texts = ocr_tokens or []

    if model_variant.lower() == "b1":
        prediction = engine.infer_b1(image, question, ocr_texts)
    elif model_variant.lower() in {"b2", "b2_dpo"}:
        prediction = engine.infer_b2(image, question, ocr_texts)
    else:
        raise ValueError("This CLI supports b1, b2, b2_dpo variants.")

    logger.info("Prediction: %s", prediction)
    print(prediction)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-sample inference.")
    parser.add_argument("--model_variant", type=str, default="b1", choices=["b1", "b2", "b2_dpo"])
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--ocr_tokens", nargs="*", default=[])
    parser.add_argument(
        "--config_paths",
        nargs="+",
        default=["configs/inference.yaml", "configs/model_b1.yaml", "configs/training_b.yaml"],
    )
    args = parser.parse_args()

    run_inference(
        config_paths=args.config_paths,
        model_variant=args.model_variant,
        image_path=args.image_path,
        question=args.question,
        adapter_path=args.adapter_path,
        ocr_tokens=args.ocr_tokens,
    )


if __name__ == "__main__":
    main()
