"""Export consolidated evaluation results into CSV/Markdown tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


DEFAULT_MODELS = ["a1", "a2", "b1", "b2", "b2_dpo"]


def load_eval_result(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def export_results(outputs_dir: str, models: List[str], csv_path: str, markdown_path: str) -> None:
    rows: List[Dict[str, Any]] = []

    for model_name in models:
        path = Path(outputs_dir) / f"{model_name}_eval_results.json"
        if not path.exists():
            continue
        rows.append(load_eval_result(path))

    if not rows:
        raise FileNotFoundError("No evaluation result files found.")

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["anls", "exact_match"], ascending=False)

    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    markdown_table = df.to_markdown(index=False)
    Path(markdown_path).parent.mkdir(parents=True, exist_ok=True)
    Path(markdown_path).write_text(markdown_table, encoding="utf-8")

    print(f"Saved CSV: {csv_path}")
    print(f"Saved Markdown: {markdown_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export OCR-VQA model comparison tables.")
    parser.add_argument("--outputs_dir", type=str, default="outputs")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--csv_path", type=str, default="outputs/model_comparison.csv")
    parser.add_argument("--markdown_path", type=str, default="outputs/model_comparison.md")
    args = parser.parse_args()

    export_results(args.outputs_dir, args.models, args.csv_path, args.markdown_path)
