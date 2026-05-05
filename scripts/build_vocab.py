"""Build closed-set answer vocabulary from training answers."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Dict, List

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config_loader import load_configs, render_config, to_plain_dict
from modules.dataset_format import load_standardized_records
from modules.runtime_utils import resolve_config_paths
from modules.tokenizer_utils import build_answer_vocab_from_answers, save_answer_vocab


def _load_training_answers(train_json: str, sample_limit: int | None = None) -> List[str]:
    records = load_standardized_records(train_json, sample_limit=sample_limit)
    return [str(r["answer"]).strip() for r in records]


def run_build_vocab(config_paths: List[str], output_path: str, min_freq: int) -> None:
    cfg = load_configs(
        config_paths,
        required_fields=["dataset.train_json", "training.seed"],
        seed_key_candidates=["training.seed"],
    )
    cfg_dict: Dict[str, Any] = resolve_config_paths(to_plain_dict(cfg))
    print("Loaded config:")
    print(render_config(cfg))

    answers = _load_training_answers(
        cfg_dict["dataset"]["train_json"],
        sample_limit=cfg_dict["dataset"].get("train_sample_limit"),
    )
    vocab = build_answer_vocab_from_answers(answers, min_freq=min_freq)
    save_answer_vocab(vocab, output_path)

    print(f"Saved answer vocab to: {output_path}")
    print(f"Vocabulary size: {len(vocab.token_to_id)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build answer vocabulary from training split.")
    parser.add_argument(
        "--config_paths",
        nargs="+",
        default=["configs/dataset.yaml", "configs/training_a.yaml"],
        help="Config paths merged in order.",
    )
    parser.add_argument("--output_path", type=str, default="data/processed/answer_vocab.json")
    parser.add_argument("--min_freq", type=int, default=1)
    args = parser.parse_args()

    run_build_vocab(args.config_paths, args.output_path, args.min_freq)
