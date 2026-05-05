"""Unified evaluation script for OCR-VQA model variants."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from PIL import Image

from models.model_b_qlora import ModelBQLoRA
from models.model_b_zeroshot import ModelBZeroShot
from modules.answer_utils import compute_exact_match
from modules.config_loader import load_configs, render_config, set_global_seed, to_plain_dict
from modules.dataset_format import load_standardized_records
from modules.dataset_loader import VQACollator, build_dataloaders, load_split_datasets
from modules.logger import get_default_log_path, setup_logger
from modules.metrics import compute_all_metrics, compute_anls
from modules.preprocessor import DirectionAPreprocessor
from modules.runtime_utils import get_project_root, resolve_config_paths, resolve_project_path
from modules.tokenizer_utils import load_answer_vocab, load_phobert_tokenizer


def _load_split_records(split_json: str, sample_limit: Optional[int]) -> List[Dict[str, Any]]:
    return load_standardized_records(split_json, sample_limit=sample_limit)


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


def _resolve_image(images_dir: str, raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    p2 = Path(images_dir) / raw_path
    if p2.exists():
        return p2
    return Path(images_dir) / Path(raw_path).name


def _write_predictions_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    out = resolve_project_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_eval_json(path: str, payload: Dict[str, Any]) -> None:
    out = resolve_project_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    moved: Dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device, non_blocking=True)
        else:
            moved[key] = value
    return moved


@torch.no_grad()
def evaluate_direction_a(
    cfg: Dict[str, Any],
    model_type: str,
    checkpoint_path: str,
    split: str,
) -> Dict[str, Any]:
    answer_vocab = load_answer_vocab(str(resolve_project_path("data/processed/answer_vocab.json")))
    tokenizer = load_phobert_tokenizer(cfg["model"]["text_encoder"]["model_name"])
    preprocessor = DirectionAPreprocessor(cfg, is_train=False)

    datasets = load_split_datasets(cfg["dataset"], cfg["ocr"], transform=preprocessor)
    collator = VQACollator(
        tokenizer=tokenizer,
        max_question_len=int(cfg["model"]["text_encoder"]["max_question_len"]),
        max_ocr_tokens=int(cfg["model"]["ocr"]["max_ocr_tokens"]),
    )
    loaders = build_dataloaders(
        datasets,
        collator=collator,
        batch_size=int(cfg.get("evaluation", {}).get("batch_size", 1)),
        num_workers=1,
    )
    loader = loaders[split]

    if model_type.lower() == "a1":
        from models.model_a1 import ModelA1

        model = ModelA1(
            config=cfg,
            vocab_size=len(answer_vocab.token_to_id),
            answer_special_ids={
                "pad_id": answer_vocab.pad_id,
                "sos_id": answer_vocab.sos_id,
                "eos_id": answer_vocab.eos_id,
                "unk_id": answer_vocab.unk_id,
            },
        )
    else:
        from models.model_a2 import ModelA2

        model = ModelA2(
            config=cfg,
            vocab_size=len(answer_vocab.token_to_id),
            answer_special_ids={
                "pad_id": answer_vocab.pad_id,
                "sos_id": answer_vocab.sos_id,
                "eos_id": answer_vocab.eos_id,
                "unk_id": answer_vocab.unk_id,
            },
        )

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    preds: List[str] = []
    refs: List[str] = []
    alt_refs: List[List[str]] = []
    ocr_tokens_all: List[List[str]] = []
    pred_rows: List[Dict[str, Any]] = []

    for batch in loader:
        batch = _to_device(batch, device)
        batch_start = time.perf_counter()
        out = model(batch, target_ids=None)
        batch_latency = time.perf_counter() - batch_start
        tokens = out["decoder"]["tokens"]

        for i in range(tokens.shape[0]):
            pred = answer_vocab.decode_answer(tokens[i].tolist())
            gt = batch["answers"][i]
            image_id = batch["image_ids"][i]
            question = batch["questions"][i]
            all_answers = [str(x) for x in batch.get("all_answers", [[gt]])[i]]

            ocr_tokens = [x.get("text", "") for x in datasets[split].ocr_cache_map.get(image_id, [])]

            preds.append(pred)
            refs.append(gt)
            alt_refs.append(all_answers)
            ocr_tokens_all.append(ocr_tokens)

            anls_val = float(compute_anls(pred, gt, threshold=float(cfg["evaluation"]["anls_threshold"])))
            em_val = float(compute_exact_match(pred, gt))
            pred_rows.append(
                {
                    "image_id": image_id,
                    "question": question,
                    "ground_truth": gt,
                    "prediction": pred,
                    "anls": anls_val,
                    "exact_match": em_val,
                    "latency_sec": float(batch_latency / max(1, tokens.shape[0])),
                }
            )

    metrics = compute_all_metrics(
        predictions=preds,
        references=refs,
        ocr_tokens_per_sample=ocr_tokens_all,
        alt_references=alt_refs,
        anls_threshold=float(cfg["evaluation"]["anls_threshold"]),
        bert_score_lang=cfg["evaluation"]["bert_score_lang"],
        bert_score_model=cfg["evaluation"]["bert_score_model"],
        bert_score_device=cfg["evaluation"].get("bert_score_device", "cpu"),
        compute_bert=bool(cfg["evaluation"].get("compute_bert_score", True)),
    )

    return {
        "predictions": pred_rows,
        "metrics": metrics,
    }


@torch.no_grad()
def evaluate_direction_b(
    cfg: Dict[str, Any],
    model_variant: str,
    split: str,
    adapter_path: Optional[str] = None,
) -> Dict[str, Any]:
    split_file_key = {"train": "train_json", "dev": "dev_json", "test": "test_json"}[split]
    split_limit_key = {"train": "train_sample_limit", "dev": "val_sample_limit", "test": "test_sample_limit"}[split]
    records = _load_split_records(cfg["dataset"][split_file_key], cfg["dataset"].get(split_limit_key))

    cache_key = {"train": "cache_file_train", "dev": "cache_file_dev", "test": "cache_file_test"}[split]
    ocr_map = _load_ocr_map(cfg["ocr"][cache_key])

    if model_variant.lower() == "b1":
        model = ModelBZeroShot(model_name=cfg["model"]["model_name_or_path"])
        infer_fn = lambda img, q, ocr: model.predict(img, q, ocr_tokens=ocr)
    else:
        if adapter_path is None:
            if model_variant.lower() == "b2":
                adapter_path = str(resolve_project_path("checkpoints/model_b2/final"))
            else:
                adapter_path = str(resolve_project_path("checkpoints/model_b2_dpo"))
        adapter_path = str(resolve_project_path(adapter_path))
        model = ModelBQLoRA(
            model_name=cfg["model"]["model_name_or_path"],
            lora_cfg=cfg["model"].get("lora", {}),
            quant_cfg=cfg["model"].get("quantization", {}),
            gradient_checkpointing=False,
            device_map="auto",
            adapter_path=adapter_path,
            train_mode=False,
        )
        infer_fn = lambda img, q, ocr: model.generate(img, q, ocr_tokens=ocr, do_sample=False)

    preds: List[str] = []
    refs: List[str] = []
    alt_refs: List[List[str]] = []
    ocr_tokens_all: List[List[str]] = []
    pred_rows: List[Dict[str, Any]] = []

    for row in records:
        image_id = str(row["image_id"])
        image_path = _resolve_image(cfg["dataset"]["images_dir"], str(row["image_path"]))
        if not image_path.exists():
            continue

        image = Image.open(image_path).convert("RGB")
        question = str(row["question"])
        gt = str(row["answer"])
        all_answers = [str(x) for x in row.get("answers", [gt])]
        ocr_tokens = [str(t.get("text", "")) for t in ocr_map.get(image_id, [])]

        infer_out = infer_fn(image, question, ocr_tokens)
        pred = infer_out["prediction"]
        latency_sec = float(infer_out.get("latency_sec", 0.0))
        preds.append(pred)
        refs.append(gt)
        alt_refs.append(all_answers)
        ocr_tokens_all.append(ocr_tokens)

        pred_rows.append(
            {
                "image_id": image_id,
                "question": question,
                "ground_truth": gt,
                "prediction": pred,
                "anls": float(compute_anls(pred, gt, threshold=float(cfg["evaluation"]["anls_threshold"]))),
                "exact_match": float(compute_exact_match(pred, gt)),
                "latency_sec": latency_sec,
            }
        )

    metrics = compute_all_metrics(
        predictions=preds,
        references=refs,
        ocr_tokens_per_sample=ocr_tokens_all,
        alt_references=alt_refs,
        anls_threshold=float(cfg["evaluation"]["anls_threshold"]),
        bert_score_lang=cfg["evaluation"]["bert_score_lang"],
        bert_score_model=cfg["evaluation"]["bert_score_model"],
        bert_score_device=cfg["evaluation"].get("bert_score_device", "cpu"),
        compute_bert=bool(cfg["evaluation"].get("compute_bert_score", True)),
    )

    return {
        "predictions": pred_rows,
        "metrics": metrics,
    }


def run_evaluation(
    config_paths: List[str],
    model_variant: str,
    split: str,
    checkpoint_path: Optional[str],
    adapter_path: Optional[str],
) -> None:
    effective_paths = list(config_paths)
    if model_variant.lower() == "a1" and not any("model_a1.yaml" in p for p in effective_paths):
        effective_paths.append("configs/model_a1.yaml")
    if model_variant.lower() == "a2" and not any("model_a2.yaml" in p for p in effective_paths):
        effective_paths.append("configs/model_a2.yaml")
    if model_variant.lower() == "b1" and not any("model_b1.yaml" in p for p in effective_paths):
        effective_paths.append("configs/model_b1.yaml")
    if model_variant.lower() in {"b2", "b2_dpo"} and not any("model_b2.yaml" in p for p in effective_paths):
        effective_paths.append("configs/model_b2.yaml")

    cfg = load_configs(
        effective_paths,
        required_fields=[
            "dataset.images_dir",
            "evaluation.bert_score_model",
            "evaluation.anls_threshold",
        ],
        seed_key_candidates=["training.seed"],
    )
    cfg_dict: Dict[str, Any] = resolve_config_paths(to_plain_dict(cfg))
    if "training" not in cfg_dict or "seed" not in cfg_dict.get("training", {}):
        set_global_seed(42)
    logger = setup_logger("evaluate", get_default_log_path(f"evaluate_{model_variant}_{split}"))

    logger.info("Project root: %s", get_project_root())
    logger.info("Config:\n%s", render_config(cfg))
    logger.info("Resolved dataset root: %s", cfg_dict["dataset"]["root_dir"])

    if model_variant.lower() in {"a1", "a2"}:
        if checkpoint_path is None:
            raise ValueError("checkpoint_path is required for A1/A2 evaluation")
        result = evaluate_direction_a(cfg_dict, model_variant, checkpoint_path, split)
    elif model_variant.lower() in {"b1", "b2", "b2_dpo"}:
        result = evaluate_direction_b(cfg_dict, model_variant, split, adapter_path=adapter_path)
    else:
        raise ValueError(f"Unsupported model_variant: {model_variant}")

    metrics = result["metrics"]
    predictions = result["predictions"]

    metric_payload = {
        "model": model_variant,
        "split": split,
        "num_samples": len(predictions),
        "exact_match": metrics["exact_match"],
        "vqa_soft_accuracy": metrics["vqa_soft_accuracy"],
        "anls": metrics["anls"],
        "rouge_l": metrics["rouge_l"],
        "bleu_1": metrics["bleu_1"],
        "bleu_4": metrics["bleu_4"],
        "bert_score_f1": metrics["bert_score_f1"],
        "ocr_grounding_accuracy_correct": metrics["ocr_grounding_accuracy_correct"],
        "ocr_grounding_accuracy_all": metrics["ocr_grounding_accuracy_all"],
    }

    pred_path = f"outputs/{model_variant}_{split}_predictions.jsonl"
    eval_path = f"outputs/{model_variant}_{split}_eval_results.json"
    _write_predictions_jsonl(pred_path, predictions)
    _write_eval_json(eval_path, metric_payload)
    logger.info("Saved predictions to %s", pred_path)
    logger.info("Saved metrics to %s", eval_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate OCR-VQA models.")
    parser.add_argument("--model_variant", type=str, required=True, choices=["a1", "a2", "b1", "b2", "b2_dpo"])
    parser.add_argument("--split", type=str, default="test", choices=["train", "dev", "test"])
    parser.add_argument("--checkpoint_path", type=str, default=None)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument(
        "--config_paths",
        nargs="+",
        default=[
            "configs/dataset.yaml",
            "configs/ocr.yaml",
            "configs/preprocessing.yaml",
            "configs/evaluation.yaml",
            "configs/training_a.yaml",
            "configs/model_a1.yaml",
        ],
    )
    args = parser.parse_args()

    run_evaluation(
        config_paths=args.config_paths,
        model_variant=args.model_variant,
        split=args.split,
        checkpoint_path=args.checkpoint_path,
        adapter_path=args.adapter_path,
    )


if __name__ == "__main__":
    main()
