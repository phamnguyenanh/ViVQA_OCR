"""Build DPO preference pairs from B2 model outputs using greedy vs sampling."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.model_b_qlora import ModelBQLoRA, build_b2_prompt
from modules.answer_utils import compute_exact_match, normalize_answer
from modules.config_loader import load_configs, render_config, to_plain_dict
from modules.dataset_format import load_standardized_records
from modules.logger import get_default_log_path, setup_logger
from modules.metrics import compute_anls
from modules.runtime_utils import resolve_config_paths, resolve_project_path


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


def _resolve_image(images_dir: str, raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    p2 = Path(images_dir) / raw_path
    if p2.exists():
        return p2
    return Path(images_dir) / Path(raw_path).name


def _select_split_files(cfg: Dict[str, Any], split: str) -> tuple[str, str, Optional[int]]:
    if split == "train":
        return cfg["dataset"]["train_json"], cfg["ocr"]["cache_file_train"], cfg["dataset"].get("train_sample_limit")
    if split == "dev":
        return cfg["dataset"]["dev_json"], cfg["ocr"]["cache_file_dev"], cfg["dataset"].get("val_sample_limit")
    if split == "test":
        return cfg["dataset"]["test_json"], cfg["ocr"]["cache_file_test"], cfg["dataset"].get("test_sample_limit")
    raise ValueError(f"Unsupported split: {split}")


def build_dpo_pairs(
    config_paths: List[str],
    output_path: str,
    adapter_path: str,
    split: str,
    max_samples: int,
    min_pairs: int = 100,
) -> Dict[str, Any]:
    cfg = load_configs(
        config_paths,
        required_fields=[
            "dataset.images_dir",
            "model.model_name_or_path",
            "training.seed",
        ],
        seed_key_candidates=["training.seed"],
    )
    cfg_dict: Dict[str, Any] = resolve_config_paths(to_plain_dict(cfg))

    logger = setup_logger("dpo_data_builder", get_default_log_path("dpo_data_builder"))
    logger.info("Config:\n%s", render_config(cfg))

    split_json, ocr_jsonl, default_limit = _select_split_files(cfg_dict, split)
    limit = max_samples if max_samples > 0 else default_limit

    records = _load_json(split_json, limit)
    ocr_map = _load_ocr_map(ocr_jsonl)

    model = ModelBQLoRA(
        model_name=cfg_dict["model"]["model_name_or_path"],
        lora_cfg=cfg_dict["model"].get("lora", {}),
        quant_cfg=cfg_dict["model"].get("quantization", {}),
        gradient_checkpointing=False,
        device_map="auto",
        adapter_path=adapter_path,
        train_mode=False,
    )
    model.model.eval()

    out_file = resolve_project_path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    total_processed = 0
    discarded_both_wrong = 0
    discarded_identical = 0
    kept = 0
    chosen_anls_bins: Counter[str] = Counter()

    with out_file.open("w", encoding="utf-8") as f:
        for row in tqdm(records, desc="Building DPO pairs"):
            image_path = _resolve_image(cfg_dict["dataset"]["images_dir"], str(row["image_path"]))
            if not image_path.exists():
                continue
            image = Image.open(image_path).convert("RGB")
            question = str(row["question"])
            ground_truth = str(row["answer"])
            image_id = str(row["image_id"])
            ocr_tokens = [str(t.get("text", "")) for t in ocr_map.get(image_id, [])]

            out_a = model.generate(
                image=image,
                question=question,
                ocr_tokens=ocr_tokens,
                max_new_tokens=64,
                temperature=1.0,
                top_p=1.0,
                do_sample=False,
            )
            cand_a = out_a["prediction"].strip()

            out_b = model.generate(
                image=image,
                question=question,
                ocr_tokens=ocr_tokens,
                max_new_tokens=64,
                temperature=0.9,
                top_p=0.9,
                do_sample=True,
            )
            cand_b = out_b["prediction"].strip()

            total_processed += 1
            if normalize_answer(cand_a) == normalize_answer(cand_b):
                discarded_identical += 1
                continue

            anls_a = compute_anls(cand_a, ground_truth)
            anls_b = compute_anls(cand_b, ground_truth)
            em_a = compute_exact_match(cand_a, ground_truth)
            em_b = compute_exact_match(cand_b, ground_truth)

            acceptable_a = (anls_a > 0.5) or (em_a >= 1.0)
            acceptable_b = (anls_b > 0.5) or (em_b >= 1.0)
            if not acceptable_a and not acceptable_b:
                discarded_both_wrong += 1
                continue

            if anls_a > anls_b:
                chosen, rejected, chosen_anls = cand_a, cand_b, anls_a
            elif anls_b > anls_a:
                chosen, rejected, chosen_anls = cand_b, cand_a, anls_b
            else:
                chosen, rejected, chosen_anls = cand_a, cand_b, anls_a

            prompt = build_b2_prompt(question=question, ocr_tokens=ocr_tokens)
            row_out = {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected,
            }
            f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
            kept += 1

            if chosen_anls >= 0.9:
                chosen_anls_bins[">=0.9"] += 1
            elif chosen_anls >= 0.7:
                chosen_anls_bins["0.7-0.9"] += 1
            elif chosen_anls >= 0.5:
                chosen_anls_bins["0.5-0.7"] += 1
            else:
                chosen_anls_bins["<0.5"] += 1

    if kept < min_pairs:
        logger.warning(
            "DPO pair count below recommended minimum: kept=%d < min_pairs=%d. Using available pairs.",
            kept,
            min_pairs,
        )

    stats = {
        "total_questions_processed": total_processed,
        "pairs_discarded_both_wrong": discarded_both_wrong,
        "pairs_discarded_identical": discarded_identical,
        "final_pairs_saved": kept,
        "chosen_anls_distribution": dict(chosen_anls_bins),
        "output_path": str(out_file),
    }
    logger.info("DPO data builder stats: %s", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DPO preference dataset.")
    parser.add_argument(
        "--config_paths",
        nargs="+",
        default=[
            "configs/dataset.yaml",
            "configs/ocr.yaml",
            "configs/model_b2.yaml",
            "configs/training_b.yaml",
        ],
    )
    parser.add_argument("--adapter_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="data/dpo_pairs.jsonl")
    parser.add_argument("--split", type=str, default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--max_samples", type=int, default=2000)
    parser.add_argument("--min_pairs", type=int, default=100)
    args = parser.parse_args()

    build_dpo_pairs(
        config_paths=args.config_paths,
        output_path=args.output_path,
        adapter_path=args.adapter_path,
        split=args.split,
        max_samples=args.max_samples,
        min_pairs=args.min_pairs,
    )


if __name__ == "__main__":
    main()
