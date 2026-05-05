"""Train DPO on top of B2 QLoRA model using TRL DPOTrainer."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import Dataset
from trl import DPOTrainer

from models.model_b_qlora import ModelBQLoRA
from modules.config_loader import load_configs, render_config, to_plain_dict
from modules.logger import get_default_log_path, setup_logger
from modules.runtime_utils import resolve_config_paths, resolve_project_path


try:
    from trl import DPOConfig  # type: ignore
except Exception:  # pragma: no cover
    DPOConfig = None  # type: ignore


def load_dpo_pairs(path: str) -> Dataset:
    """Load DPO pairs from JSONL file into HuggingFace Dataset."""
    rows: List[Dict[str, str]] = []
    with resolve_project_path(path).open("r", encoding="utf-8") as f:
        for line in f:
            row = line.strip()
            if not row:
                continue
            payload = json.loads(row)
            rows.append(
                {
                    "prompt": str(payload["prompt"]),
                    "chosen": str(payload["chosen"]),
                    "rejected": str(payload["rejected"]),
                }
            )
    return Dataset.from_list(rows)


def train_dpo(config_paths: List[str], dpo_pairs_path: str, sft_adapter_path: str, output_dir: str) -> None:
    cfg = load_configs(
        config_paths,
        required_fields=["model.model_name_or_path", "training.seed"],
        seed_key_candidates=["training.seed"],
    )
    cfg_dict: Dict[str, Any] = resolve_config_paths(to_plain_dict(cfg))

    logger = setup_logger("train_dpo", get_default_log_path("train_dpo"))
    logger.info("Config:\n%s", render_config(cfg))

    dataset = load_dpo_pairs(dpo_pairs_path)
    logger.info("Loaded DPO pairs: %d", len(dataset))

    model_wrapper = ModelBQLoRA(
        model_name=cfg_dict["model"]["model_name_or_path"],
        lora_cfg=cfg_dict["model"].get("lora", {}),
        quant_cfg=cfg_dict["model"].get("quantization", {}),
        gradient_checkpointing=True,
        device_map="auto",
        adapter_path=str(resolve_project_path(sft_adapter_path)),
        train_mode=True,
    )

    tokenizer = model_wrapper.tokenizer
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dpo_cfg = cfg_dict.get("training", {}).get("dpo", {})
    common_args = dict(
        output_dir=str(resolve_project_path(output_dir)),
        num_train_epochs=int(dpo_cfg.get("num_train_epochs", 1)),
        per_device_train_batch_size=int(cfg_dict["training"].get("batch_size", 1)),
        gradient_accumulation_steps=int(cfg_dict["training"].get("gradient_accumulation_steps", 1)),
        learning_rate=float(cfg_dict["training"].get("learning_rate", 5e-5)),
        logging_steps=int(dpo_cfg.get("logging_steps", 10)),
        save_steps=int(dpo_cfg.get("save_steps", 100)),
        save_total_limit=int(dpo_cfg.get("save_total_limit", 2)),
        fp16=bool(torch.cuda.is_available()),
        bf16=False,
        remove_unused_columns=False,
        report_to=[],
    )

    if DPOConfig is not None:
        dpo_args = DPOConfig(
            **common_args,
            beta=float(dpo_cfg.get("beta", 0.1)),
            max_prompt_length=int(dpo_cfg.get("max_prompt_length", 192)),
            max_length=int(dpo_cfg.get("max_length", 384)),
        )
    else:
        from transformers import TrainingArguments

        dpo_args = TrainingArguments(**common_args)

    trainer_kwargs: Dict[str, Any] = {
        "model": model_wrapper.model,
        "ref_model": None,
        "args": dpo_args,
        "train_dataset": dataset,
        "beta": float(dpo_cfg.get("beta", 0.1)),
        "max_prompt_length": int(dpo_cfg.get("max_prompt_length", 192)),
        "max_length": int(dpo_cfg.get("max_length", 384)),
    }

    init_params = inspect.signature(DPOTrainer.__init__).parameters
    if "processing_class" in init_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = DPOTrainer(**trainer_kwargs)
    trainer.train()

    out = resolve_project_path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out))
    tokenizer.save_pretrained(str(out))
    logger.info("DPO training completed and saved to %s", out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DPO training on B2 outputs.")
    parser.add_argument(
        "--config_paths",
        nargs="+",
        default=["configs/model_b2.yaml", "configs/training_b.yaml"],
    )
    parser.add_argument("--dpo_pairs_path", type=str, default="data/dpo_pairs.jsonl")
    parser.add_argument("--sft_adapter_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="checkpoints/model_b2_dpo")
    args = parser.parse_args()

    train_dpo(args.config_paths, args.dpo_pairs_path, args.sft_adapter_path, args.output_dir)


if __name__ == "__main__":
    main()
