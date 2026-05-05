"""Dataset format adapters for OCR-VQA splits.

This module normalizes different split JSON schemas into a shared record format:
    {
      "image_id": str,
      "image_path": str,
      "question": str,
      "answer": str,
      "answers": List[str],
    }
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _normalize_answers(raw_answer: Any, raw_answers: Any) -> Tuple[str, List[str]]:
    """Normalize answer fields to a canonical answer + answers list."""
    answers: List[str] = []

    if isinstance(raw_answers, list):
        answers = [str(x).strip() for x in raw_answers if str(x).strip()]
    elif raw_answers is not None:
        one = str(raw_answers).strip()
        if one:
            answers = [one]

    if raw_answer is not None:
        one = str(raw_answer).strip()
        if one:
            if one not in answers:
                answers.insert(0, one)

    answer = answers[0] if answers else ""
    return answer, answers


def _normalize_flat_record(idx: int, row: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize one already-flat record."""
    image_id_raw = row.get("image_id", row.get("id", idx))
    image_path = row.get("image_path", row.get("filename", row.get("file_name", row.get("path", ""))))
    question = row.get("question", "")
    answer, answers = _normalize_answers(row.get("answer"), row.get("answers"))

    return {
        "image_id": str(image_id_raw),
        "image_path": str(image_path),
        "question": str(question),
        "answer": str(answer),
        "answers": answers,
    }


def _from_coco_style(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert COCO-style payload with `images` and `annotations` lists."""
    images = payload.get("images", [])
    annotations = payload.get("annotations", [])

    image_map: Dict[str, str] = {}
    for image_row in images:
        img_id = str(image_row.get("id"))
        filename = image_row.get("filename", image_row.get("file_name", image_row.get("path", "")))
        image_map[img_id] = str(filename)

    records: List[Dict[str, Any]] = []
    for idx, ann in enumerate(annotations):
        img_id = str(ann.get("image_id"))
        question = ann.get("question", "")
        answer, answers = _normalize_answers(ann.get("answer"), ann.get("answers"))

        records.append(
            {
                "image_id": img_id,
                "image_path": image_map.get(img_id, ""),
                "question": str(question),
                "answer": str(answer),
                "answers": answers,
            }
        )
    return records


def load_standardized_records(path: str, sample_limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load split JSON and normalize into the shared record schema.

    Supported formats:
    - Flat list of records with fields like image_id/image_path/question/answer.
    - COCO-style dict with top-level keys `images` and `annotations`.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))

    records: List[Dict[str, Any]]
    if isinstance(payload, list):
        records = [_normalize_flat_record(i, row) for i, row in enumerate(payload)]
    elif isinstance(payload, dict) and "images" in payload and "annotations" in payload:
        records = _from_coco_style(payload)
    elif isinstance(payload, dict) and "records" in payload and isinstance(payload["records"], list):
        records = [_normalize_flat_record(i, row) for i, row in enumerate(payload["records"])]
    else:
        raise ValueError(
            f"Unsupported dataset format in {path}. Expected list records or dict with images/annotations."
        )

    # Basic validation and sanitization.
    normalized: List[Dict[str, Any]] = []
    for i, row in enumerate(records):
        for key in ["image_id", "image_path", "question", "answer"]:
            if key not in row:
                raise ValueError(f"Missing required field `{key}` in normalized record index {i} from {path}")
        if "answers" not in row or not isinstance(row["answers"], list):
            row["answers"] = [row["answer"]] if row["answer"] else []
        normalized.append(row)

    if sample_limit is not None:
        if sample_limit < 0:
            raise ValueError(f"sample_limit must be >= 0 or null, got {sample_limit}")
        normalized = normalized[:sample_limit]
    return normalized


if __name__ == "__main__":
    import json as _json

    for split_path in ["dataset/train.json", "dataset/dev.json", "dataset/test.json"]:
        p = Path(split_path)
        if not p.exists():
            continue
        rows = load_standardized_records(str(p), sample_limit=3)
        preview = _json.dumps(rows[0], ensure_ascii=True) if rows else "None"
        print(f"{split_path}: {len(rows)} samples (preview={preview})")
