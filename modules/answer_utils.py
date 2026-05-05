"""Answer normalization and simple VQA utility functions."""

from __future__ import annotations

import re
import string
import unicodedata
from typing import Iterable, List


_MULTISPACE_RE = re.compile(r"\s+")


def normalize_answer(text: str) -> str:
    """Normalize answer text for fair metric comparison.

    Steps:
    1. Unicode NFC normalization.
    2. Lowercase.
    3. Strip punctuation from beginning and end.
    4. Collapse multiple spaces.

    Vietnamese diacritics are preserved.
    """
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = cleaned.lower().strip()
    cleaned = cleaned.strip(string.punctuation + "“”‘’")
    cleaned = _MULTISPACE_RE.sub(" ", cleaned)
    return cleaned


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """Compute exact match after normalization."""
    pred = normalize_answer(prediction)
    gt = normalize_answer(ground_truth)
    return float(pred == gt)


def compute_vqa_soft_accuracy(prediction: str, ground_truths: List[str]) -> float:
    """Compute VQA soft accuracy approximation.

    For single-answer datasets, this reduces to EM unless alternatives are provided.
    """
    norm_pred = normalize_answer(prediction)
    norm_gts = [normalize_answer(gt) for gt in ground_truths if gt is not None]
    agreements = sum(1 for gt in norm_gts if gt == norm_pred)
    return min(agreements / 3.0, 1.0)


def prediction_grounded_in_ocr(prediction: str, ocr_tokens: Iterable[str]) -> bool:
    """Check if normalized prediction overlaps at least one OCR token."""
    pred = normalize_answer(prediction)
    if not pred:
        return False
    ocr_norm = {normalize_answer(tok) for tok in ocr_tokens if tok}
    if pred in ocr_norm:
        return True
    pred_words = set(pred.split())
    return any(tok and set(tok.split()) & pred_words for tok in ocr_norm)


if __name__ == "__main__":
    pred = "  Số 12A "
    gt = "số 12a"
    print("Normalized pred:", normalize_answer(pred))
    print("EM:", compute_exact_match(pred, gt))
    print("Soft acc:", compute_vqa_soft_accuracy(pred, [gt]))
    print("Grounded:", prediction_grounded_in_ocr(pred, ["số 12a", "đường trần phú"]))
