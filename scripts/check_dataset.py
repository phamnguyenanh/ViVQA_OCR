"""Dataset integrity checks for OCR-VQA splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config_loader import load_configs, render_config, to_plain_dict
from modules.dataset_format import load_standardized_records
from modules.runtime_utils import resolve_config_paths


REQUIRED_FIELDS = ["image_id", "image_path", "question", "answer"]


def _load_json(path: str) -> List[Dict[str, Any]]:
    return load_standardized_records(path, sample_limit=None)


def _resolve_image(images_dir: str, raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    p2 = Path(images_dir) / raw_path
    if p2.exists():
        return p2
    return Path(images_dir) / Path(raw_path).name


def check_split(name: str, records: List[Dict[str, Any]], images_dir: str) -> Dict[str, Any]:
    missing_fields = 0
    missing_images = 0
    duplicate_pairs = 0
    seen = set()

    for row in records:
        for field in REQUIRED_FIELDS:
            if field not in row:
                missing_fields += 1

        image_id = str(row.get("image_id", ""))
        question = str(row.get("question", ""))
        pair_key = (image_id, question)
        if pair_key in seen:
            duplicate_pairs += 1
        seen.add(pair_key)

        image_path = _resolve_image(images_dir, str(row.get("image_path", "")))
        if not image_path.exists():
            missing_images += 1

    return {
        "split": name,
        "samples": len(records),
        "missing_fields": missing_fields,
        "missing_images": missing_images,
        "duplicate_image_question_pairs": duplicate_pairs,
    }


def run_check(config_paths: List[str]) -> None:
    cfg = load_configs(
        config_paths,
        required_fields=["dataset.images_dir", "dataset.train_json", "dataset.dev_json", "dataset.test_json", "training.seed"],
        seed_key_candidates=["training.seed"],
    )
    cfg_dict: Dict[str, Any] = resolve_config_paths(to_plain_dict(cfg))
    print("Loaded config:")
    print(render_config(cfg))

    train = _load_json(cfg_dict["dataset"]["train_json"])
    dev = _load_json(cfg_dict["dataset"]["dev_json"])
    test = _load_json(cfg_dict["dataset"]["test_json"])

    reports = [
        check_split("train", train, cfg_dict["dataset"]["images_dir"]),
        check_split("dev", dev, cfg_dict["dataset"]["images_dir"]),
        check_split("test", test, cfg_dict["dataset"]["images_dir"]),
    ]

    for rep in reports:
        print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate OCR-VQA dataset integrity.")
    parser.add_argument(
        "--config_paths",
        nargs="+",
        default=["configs/dataset.yaml", "configs/training_a.yaml"],
    )
    args = parser.parse_args()
    run_check(args.config_paths)
