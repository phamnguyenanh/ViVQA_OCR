"""Training entry point for Direction B models (B1 zero-shot, B2 QLoRA)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from accelerate import Accelerator
from PIL import Image
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import get_cosine_schedule_with_warmup

from models.model_b_qlora import ModelBQLoRA
from models.model_b_zeroshot import ModelBZeroShot
from modules.checkpointer import Checkpointer
from modules.config_loader import load_configs, render_config, to_plain_dict
from modules.dataset_format import load_standardized_records
from modules.logger import get_default_log_path, setup_logger
from modules.metrics import compute_all_metrics
from modules.runtime_utils import ensure_dir, get_project_root, resolve_config_paths, resolve_project_path
from modules.trainer import EarlyStopping


class DirectionBDataset(Dataset):
    """Dataset returning raw image/question/answer/OCR token lists for Direction B."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        images_dir: str,
        ocr_map: Dict[str, List[Dict[str, Any]]],
    ) -> None:
        self.records = records
        self.images_dir = Path(images_dir)
        self.ocr_map = ocr_map

    def __len__(self) -> int:
        return len(self.records)

    def _resolve(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if p.is_absolute() and p.exists():
            return p
        p2 = self.images_dir / raw_path
        if p2.exists():
            return p2
        return self.images_dir / Path(raw_path).name

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.records[idx]
        image_id = str(row["image_id"])
        image_path = self._resolve(str(row["image_path"]))
        image = Image.open(image_path).convert("RGB")
        ocr_tokens = [str(t.get("text", "")) for t in self.ocr_map.get(image_id, [])]
        return {
            "image_id": image_id,
            "image": image,
            "question": str(row["question"]),
            "answer": str(row["answer"]),
            "all_answers": [str(x) for x in row.get("answers", [row["answer"]])],
            "ocr_tokens": ocr_tokens,
        }


def _load_json(path: str, limit: Optional[int]) -> List[Dict[str, Any]]:
    return load_standardized_records(path, sample_limit=limit)


def _load_ocr_map(path: str) -> Dict[str, List[Dict[str, Any]]]:
    cache: Dict[str, List[Dict[str, Any]]] = {}
    p = Path(path)
    if not p.exists():
        return cache
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            row = line.strip()
            if not row:
                continue
            payload = json.loads(row)
            cache[str(payload["image_id"])] = payload.get("ocr_tokens", [])
    return cache


def _collate_raw(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "image_id": [x["image_id"] for x in batch],
        "image": [x["image"] for x in batch],
        "question": [x["question"] for x in batch],
        "answer": [x["answer"] for x in batch],
        "all_answers": [x.get("all_answers", [x["answer"]]) for x in batch],
        "ocr_tokens": [x["ocr_tokens"] for x in batch],
    }


@torch.no_grad()
def run_b1_zero_shot(
    model: ModelBZeroShot,
    loader: DataLoader,
    output_path: str,
    logger: Any,
) -> Dict[str, Any]:
    preds: List[str] = []
    refs: List[str] = []
    alt_refs: List[List[str]] = []
    ocr_tokens_all: List[List[str]] = []

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        for batch in loader:
            for image_id, image, question, answer, all_answers, ocr_tokens in zip(
                batch["image_id"],
                batch["image"],
                batch["question"],
                batch["answer"],
                batch["all_answers"],
                batch["ocr_tokens"],
            ):
                result = model.predict(image=image, question=question, ocr_tokens=ocr_tokens)
                pred = result.prediction
                preds.append(pred)
                refs.append(answer)
                alt_refs.append(all_answers)
                ocr_tokens_all.append(ocr_tokens)

                row = {
                    "image_id": image_id,
                    "question": question,
                    "ground_truth": answer,
                    "prediction": pred,
                    "latency_sec": result.latency_sec,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = compute_all_metrics(
        preds,
        refs,
        alt_references=alt_refs,
        ocr_tokens_per_sample=ocr_tokens_all,
        compute_bert=False,
    )
    logger.info("B1 zero-shot metrics (subset): %s", metrics)
    return metrics


@torch.no_grad()
def evaluate_b2_subset(
    model_wrapper: ModelBQLoRA,
    loader: DataLoader,
    max_samples: int,
) -> Dict[str, float]:
    preds: List[str] = []
    refs: List[str] = []

    seen = 0
    for batch in loader:
        for image, question, answer, ocr_tokens in zip(
            batch["image"],
            batch["question"],
            batch["answer"],
            batch["ocr_tokens"],
        ):
            out = model_wrapper.generate(
                image=image,
                question=question,
                ocr_tokens=ocr_tokens,
                max_new_tokens=48,
                temperature=1.0,
                top_p=1.0,
                do_sample=False,
            )
            preds.append(out["prediction"])
            refs.append(answer)
            seen += 1
            if seen >= max_samples:
                break
        if seen >= max_samples:
            break

    metrics = compute_all_metrics(preds, refs, compute_bert=False)
    return {
        "exact_match": float(metrics["exact_match"]),
        "anls": float(metrics["anls"]),
    }


def train_b2_qlora(config_paths: List[str], run_name: str, zero_shot_samples: int) -> None:
    cfg = load_configs(
        config_paths,
        required_fields=[
            "dataset.images_dir",
            "dataset.train_json",
            "dataset.dev_json",
            "ocr.cache_file_train",
            "ocr.cache_file_dev",
            "training.seed",
            "training.batch_size",
            "training.learning_rate",
            "training.num_epochs",
            "model.model_name_or_path",
        ],
        seed_key_candidates=["training.seed"],
    )
    cfg_dict: Dict[str, Any] = resolve_config_paths(to_plain_dict(cfg))

    run_dir = ensure_dir(resolve_project_path(Path("checkpoints") / run_name))
    logger = setup_logger("train_direction_b", get_default_log_path(run_name))
    logger.info("Project root: %s", get_project_root())
    logger.info("Resolved config:\n%s", render_config(cfg))
    logger.info("Resolved dataset root: %s", cfg_dict["dataset"]["root_dir"])

    accelerator = Accelerator(
        mixed_precision=cfg_dict["training"].get("mixed_precision", "fp16"),
        gradient_accumulation_steps=int(cfg_dict["training"].get("gradient_accumulation_steps", 1)),
    )
    if accelerator.num_processes > 1:
        logger.warning(
            "Direction B is configured for single-process QLoRA stability. "
            "Current num_processes=%d may increase complexity.",
            accelerator.num_processes,
        )

    train_records = _load_json(cfg_dict["dataset"]["train_json"], cfg_dict["dataset"].get("train_sample_limit"))
    dev_records = _load_json(cfg_dict["dataset"]["dev_json"], cfg_dict["dataset"].get("val_sample_limit"))

    train_ocr = _load_ocr_map(cfg_dict["ocr"]["cache_file_train"])
    dev_ocr = _load_ocr_map(cfg_dict["ocr"]["cache_file_dev"])

    train_ds = DirectionBDataset(train_records, cfg_dict["dataset"]["images_dir"], train_ocr)
    dev_ds = DirectionBDataset(dev_records, cfg_dict["dataset"]["images_dir"], dev_ocr)

    num_workers = int(cfg_dict["training"].get("num_workers", 2))
    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg_dict["training"]["batch_size"]),
        shuffle=True,
        num_workers=num_workers,
        collate_fn=_collate_raw,
        pin_memory=pin_memory,
        persistent_workers=False,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=1,
        shuffle=False,
        num_workers=min(1, num_workers),
        collate_fn=_collate_raw,
        pin_memory=pin_memory,
    )

    if zero_shot_samples > 0:
        b1_subset_records = dev_records[:zero_shot_samples]
        b1_subset_ds = DirectionBDataset(b1_subset_records, cfg_dict["dataset"]["images_dir"], dev_ocr)
        b1_loader = DataLoader(b1_subset_ds, batch_size=1, shuffle=False, collate_fn=_collate_raw)
        b1_model = ModelBZeroShot(model_name=cfg_dict["model"]["model_name_or_path"])
        run_b1_zero_shot(b1_model, b1_loader, str(resolve_project_path("outputs/b1_val_predictions.jsonl")), logger)
        # Free B1 model memory before loading B2
        del b1_model, b1_loader, b1_subset_ds
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Freed B1 zero-shot model memory")

    resume_adapter = cfg_dict["training"].get("resume_from_checkpoint")
    if resume_adapter:
        resume_adapter = str(resolve_project_path(str(resume_adapter)))

    local_device_map: Optional[Any] = None
    if torch.cuda.is_available():
        if accelerator.num_processes > 1:
            local_device_map = {"": accelerator.local_process_index}
        else:
            local_device_map = "auto" if torch.cuda.device_count() > 1 else {"": 0}

    model_wrapper = ModelBQLoRA(
        model_name=cfg_dict["model"]["model_name_or_path"],
        lora_cfg=cfg_dict["model"].get("lora", {}),
        quant_cfg=cfg_dict["model"].get("quantization", {}),
        gradient_checkpointing=bool(cfg_dict["model"].get("gradient_checkpointing", True)),
        device_map=local_device_map,
        adapter_path=resume_adapter,
        train_mode=True,
    )
    model_wrapper.print_trainable_parameters()

    optimizer = AdamW(
        [p for p in model_wrapper.model.parameters() if p.requires_grad],
        lr=float(cfg_dict["training"]["learning_rate"]),
        weight_decay=float(cfg_dict["training"].get("weight_decay", 0.0)),
    )

    num_update_steps_per_epoch = math.ceil(len(train_loader) / accelerator.gradient_accumulation_steps)
    total_steps = max(1, num_update_steps_per_epoch * int(cfg_dict["training"]["num_epochs"]))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * float(cfg_dict["training"].get("warmup_ratio", 0.05)))),
        num_training_steps=total_steps,
    )

    optimizer, train_loader, scheduler = accelerator.prepare(optimizer, train_loader, scheduler)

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

    max_seq_len = int(cfg_dict["training"].get("max_seq_len", 512))
    max_eval_samples = int(cfg_dict["training"].get("eval_subset_size", 256))

    for epoch in range(1, int(cfg_dict["training"]["num_epochs"]) + 1):
        model_wrapper.model.train()
        running_loss = 0.0
        update_steps = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            with accelerator.accumulate(model_wrapper.model):
                encoded = model_wrapper.encode_supervised_batch(
                    images=batch["image"],
                    questions=batch["question"],
                    answers=batch["answer"],
                    ocr_tokens_batch=batch["ocr_tokens"],
                    max_seq_len=max_seq_len,
                )
                encoded = {
                    k: v.to(accelerator.device) if hasattr(v, "to") else v
                    for k, v in encoded.items()
                }

                outputs = model_wrapper.model(**encoded)
                loss = outputs.loss

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        model_wrapper.model.parameters(),
                        float(cfg_dict["training"].get("max_grad_norm", 1.0)),
                    )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                running_loss += float(loss.detach().item())
                update_steps += 1

            # Free intermediate tensors to prevent VRAM accumulation
            del encoded, outputs, loss
            if torch.cuda.is_available() and (step_idx % 50 == 0):
                torch.cuda.empty_cache()

        avg_loss = running_loss / max(1, update_steps)
        logger.info("Epoch=%d | avg_train_loss=%.6f", epoch, avg_loss)

        model_wrapper.model.eval()
        val_metrics = evaluate_b2_subset(model_wrapper, dev_loader, max_samples=max_eval_samples)
        logger.info("Epoch=%d | val_metrics=%s", epoch, val_metrics)

        adapter_dir = run_dir / f"epoch_{epoch:02d}"
        if accelerator.is_main_process:
            model_wrapper.save_adapter(str(adapter_dir))
            meta = {
                "epoch": epoch,
                "avg_train_loss": avg_loss,
                "val_metrics": val_metrics,
            }
            (adapter_dir / "train_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            logger.info("Saved adapter checkpoint: %s", adapter_dir)

        early_stopper.step(float(val_metrics["anls"]), model_wrapper.model, str(adapter_dir))
        if early_stopper.should_stop:
            logger.info("Early stopping triggered for Direction B.")
            early_stopper.restore(model_wrapper.model)
            break

    final_dir = run_dir / "final"
    if accelerator.is_main_process:
        model_wrapper.save_adapter(str(final_dir))
        logger.info("Training completed. Final adapter: %s", final_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Direction B models.")
    parser.add_argument("--run_name", type=str, default="direction_b_run")
    parser.add_argument("--zero_shot_samples", type=int, default=100)
    parser.add_argument(
        "--config_paths",
        nargs="+",
        default=[
            "configs/dataset.yaml",
            "configs/ocr.yaml",
            "configs/training_b.yaml",
            "configs/model_b2.yaml",
        ],
    )
    args = parser.parse_args()

    train_b2_qlora(config_paths=args.config_paths, run_name=args.run_name, zero_shot_samples=args.zero_shot_samples)


if __name__ == "__main__":
    main()
