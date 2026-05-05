"""Utility helpers for Gradio demo and human evaluation logs."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict


def append_human_eval_log(
    model: str,
    image_id: str,
    question: str,
    prediction: str,
    star_rating: int,
    comment: str,
    log_path: str = "demo/human_eval_log.jsonl",
) -> None:
    """Append one human evaluation record to JSONL log."""
    row: Dict[str, Any] = {
        "timestamp": datetime.utcnow().isoformat(),
        "model": model,
        "image_id": image_id,
        "question": question,
        "prediction": prediction,
        "star_rating": int(star_rating),
        "comment": comment,
    }

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    append_human_eval_log(
        model="smoke",
        image_id="img_001",
        question="Biển báo ghi gì?",
        prediction="cấm đỗ xe",
        star_rating=5,
        comment="smoke test",
    )
    print("demo_utils smoke test completed")
