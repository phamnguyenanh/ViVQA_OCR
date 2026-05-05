"""Training entry point for Direction A models (A1 and A2)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch
from accelerate import Accelerator

from modules.answer_utils import normalize_answer
from modules.checkpointer import Checkpointer
from modules.config_loader import load_configs, render_config, to_plain_dict
from modules.dataset_format import load_standardized_records
from modules.dataset_loader import VQACollator, build_dataloaders, load_split_datasets
from modules.logger import get_default_log_path, setup_logger
from modules.metrics import compute_anls
from modules.preprocessor import DirectionAPreprocessor
from modules.runtime_utils import ensure_dir, get_project_root, resolve_config_paths, resolve_project_path
from modules.tokenizer_utils import (
    AnswerVocab,
    build_answer_vocab_from_answers,
    load_answer_vocab,
    load_phobert_tokenizer,
    save_answer_vocab,
)
from modules.trainer import EarlyStopping, DirectionATrainer, build_cosine_scheduler, build_direction_a_optimizer


class DirectionACollator(VQACollator):
    """Extended collator adding answer token ids and OCR-to-vocab ids."""

    def __init__(
        self,
        answer_vocab: AnswerVocab,
        max_answer_len: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.answer_vocab = answer_vocab
        self.max_answer_len = max_answer_len

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        collated = super().__call__(batch)

        answer_ids = [self.answer_vocab.encode_answer(normalize_answer(item["answer"]), self.max_answer_len) for item in batch]
        collated["answer_token_ids"] = torch.tensor(answer_ids, dtype=torch.long)

        ocr_vocab_ids = torch.full_like(collated["ocr_text_ids"], fill_value=self.answer_vocab.unk_id)
        for b_idx, item in enumerate(batch):
            tokens = item["ocr_tokens"][: self.max_ocr_tokens]
            for t_idx, token_info in enumerate(tokens):
                token_text = normalize_answer(str(token_info.get("text", "")))
                ocr_vocab_ids[b_idx, t_idx] = self.answer_vocab.token_to_id.get(token_text, self.answer_vocab.unk_id)
        collated["ocr_token_vocab_ids"] = ocr_vocab_ids
        return collated


@torch.no_grad()
def evaluate_on_dev(model: torch.nn.Module, dev_loader: Any, answer_vocab: AnswerVocab) -> Dict[str, float]:
    """Lightweight validation for early stopping (ANLS + EM)."""
    model.eval()
    preds: List[str] = []
    gts: List[str] = []

    for batch in dev_loader:
        out = model(batch, target_ids=None)
        token_ids = out["decoder"]["tokens"]
        for seq in token_ids:
            preds.append(answer_vocab.decode_answer(seq.tolist()))
        gts.extend(batch["answers"])

    em_scores = [1.0 if normalize_answer(p) == normalize_answer(g) else 0.0 for p, g in zip(preds, gts)]
    anls_scores = [compute_anls(p, g) for p, g in zip(preds, gts)]

    return {
        "exact_match": float(sum(em_scores) / len(em_scores) if em_scores else 0.0),
        "anls": float(sum(anls_scores) / len(anls_scores) if anls_scores else 0.0),
    }


def build_or_load_answer_vocab(dataset_cfg: Dict[str, Any], vocab_path: str) -> AnswerVocab:
    vocab_file = Path(vocab_path)
    if vocab_file.exists():
        return load_answer_vocab(str(vocab_file))

    records = load_standardized_records(
        dataset_cfg["train_json"],
        sample_limit=dataset_cfg.get("train_sample_limit"),
    )

    answers = [normalize_answer(str(r["answer"])) for r in records]
    vocab = build_answer_vocab_from_answers(answers)
    save_answer_vocab(vocab, str(vocab_file))
    return vocab


def train_direction_a(config_paths: List[str], model_type: str, run_name: str) -> None:
    effective_config_paths = list(config_paths)
    if not any("model_a1.yaml" in p or "model_a2.yaml" in p for p in effective_config_paths):
        effective_config_paths.append("configs/model_a1.yaml" if model_type.lower() == "a1" else "configs/model_a2.yaml")

    cfg = load_configs(
        effective_config_paths,
        required_fields=[
            "dataset.train_json",
            "ocr.cache_file_train",
            "preprocessing.image_size",
            "training.seed",
            "training.batch_size",
            "training.num_epochs",
            "model.name",
        ],
        seed_key_candidates=["training.seed"],
    )
    cfg_dict: Dict[str, Any] = resolve_config_paths(to_plain_dict(cfg))

    run_dir = ensure_dir(resolve_project_path(Path("checkpoints") / run_name))
    logger = setup_logger("train_direction_a", get_default_log_path(run_name))
    logger.info("Project root: %s", get_project_root())
    logger.info("Resolved config:\n%s", render_config(cfg))
    logger.info("Resolved dataset root: %s", cfg_dict["dataset"]["root_dir"])

    accelerator = Accelerator(
        mixed_precision=cfg_dict["training"].get("mixed_precision", "fp16"),
        gradient_accumulation_steps=int(cfg_dict["training"].get("gradient_accumulation_steps", 1)),
    )

    preprocessor = DirectionAPreprocessor(cfg_dict, is_train=True)
    tokenizer = load_phobert_tokenizer(cfg_dict["model"]["text_encoder"]["model_name"])

    answer_vocab_path = str(resolve_project_path("data/processed/answer_vocab.json"))
    answer_vocab = build_or_load_answer_vocab(cfg_dict["dataset"], answer_vocab_path)
    logger.info("Answer vocabulary size=%d", len(answer_vocab.token_to_id))

    datasets = load_split_datasets(cfg_dict["dataset"], cfg_dict["ocr"], transform=preprocessor)

    collator = DirectionACollator(
        answer_vocab=answer_vocab,
        max_answer_len=int(cfg_dict["model"]["decoder"]["max_answer_len"]),
        tokenizer=tokenizer,
        max_question_len=int(cfg_dict["model"]["text_encoder"]["max_question_len"]),
        max_ocr_tokens=int(cfg_dict["model"]["ocr"]["max_ocr_tokens"]),
    )

    loaders = build_dataloaders(
        datasets,
        collator=collator,
        batch_size=int(cfg_dict["training"]["batch_size"]),
        num_workers=int(cfg_dict["training"].get("num_workers", 2)),
    )

    if model_type.lower() == "a1":
        from models.model_a1 import ModelA1

        model = ModelA1(
            config=cfg_dict,
            vocab_size=len(answer_vocab.token_to_id),
            answer_special_ids={
                "pad_id": answer_vocab.pad_id,
                "sos_id": answer_vocab.sos_id,
                "eos_id": answer_vocab.eos_id,
                "unk_id": answer_vocab.unk_id,
            },
        )
    elif model_type.lower() == "a2":
        from models.model_a2 import ModelA2

        model = ModelA2(
            config=cfg_dict,
            vocab_size=len(answer_vocab.token_to_id),
            answer_special_ids={
                "pad_id": answer_vocab.pad_id,
                "sos_id": answer_vocab.sos_id,
                "eos_id": answer_vocab.eos_id,
                "unk_id": answer_vocab.unk_id,
            },
        )
    else:
        raise ValueError(f"Unsupported model_type={model_type}, expected a1 or a2")

    optimizer = build_direction_a_optimizer(model, cfg_dict["training"])

    num_update_steps_per_epoch = (len(loaders["train"]) + accelerator.gradient_accumulation_steps - 1) // accelerator.gradient_accumulation_steps
    total_steps = max(1, num_update_steps_per_epoch * int(cfg_dict["training"]["num_epochs"]))
    scheduler = build_cosine_scheduler(
        optimizer=optimizer,
        num_training_steps=total_steps,
        warmup_ratio=float(cfg_dict["training"].get("warmup_ratio", 0.1)),
    )

    model, optimizer, loaders["train"], loaders["dev"], scheduler = accelerator.prepare(
        model,
        optimizer,
        loaders["train"],
        loaders["dev"],
        scheduler,
    )

    early_cfg = cfg_dict["training"]["early_stopping"]
    early_stopper = EarlyStopping(
        monitor=early_cfg["monitor"],
        mode=early_cfg["mode"],
        patience=int(early_cfg["patience"]),
        min_delta=float(early_cfg["min_delta"]),
        restore_best_weights=bool(early_cfg["restore_best_weights"]),
        logger=logger,
    )

    checkpointer = Checkpointer(str(run_dir))

    start_epoch = 1
    resume_path = cfg_dict["training"].get("resume_from_checkpoint")
    if resume_path:
        resume_meta = checkpointer.load(
            checkpoint_path=str(resume_path),
            model=accelerator.unwrap_model(model),
            optimizer=optimizer,
            scheduler=scheduler,
            map_location="cpu",
        )
        start_epoch = int(resume_meta.get("epoch", 0)) + 1
        es_state = resume_meta.get("extra_state", {}).get("early_stopping", {})
        if es_state:
            early_stopper.load_state_dict(es_state)
        logger.info("Resumed from checkpoint=%s | start_epoch=%d", resume_path, start_epoch)

    trainer = DirectionATrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        accelerator=accelerator,
        checkpointer=checkpointer,
        logger=logger,
        training_cfg=cfg_dict["training"],
        early_stopper=early_stopper,
    )

    history = trainer.train(
        run_name=run_name,
        train_loader=loaders["train"],
        dev_loader=loaders["dev"],
        answer_vocab_ids={
            "pad_id": answer_vocab.pad_id,
            "sos_id": answer_vocab.sos_id,
            "eos_id": answer_vocab.eos_id,
            "unk_id": answer_vocab.unk_id,
        },
        evaluate_fn=lambda m, d: evaluate_on_dev(m, d, answer_vocab),
        start_epoch=start_epoch,
    )

    logger.info("Training completed for %s | history=%s", run_name, history)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Direction A OCR-VQA model.")
    parser.add_argument("--model_type", type=str, choices=["a1", "a2"], required=True)
    parser.add_argument("--run_name", type=str, default="direction_a_run")
    parser.add_argument(
        "--config_paths",
        nargs="+",
        default=[
            "configs/dataset.yaml",
            "configs/ocr.yaml",
            "configs/preprocessing.yaml",
            "configs/training_a.yaml",
        ],
        help="YAML configs merged in order. Model config is auto-appended from --model_type if absent.",
    )
    args = parser.parse_args()

    train_direction_a(config_paths=args.config_paths, model_type=args.model_type, run_name=args.run_name)


if __name__ == "__main__":
    main()
