"""Evaluation metrics for Vietnamese OCR-VQA experiments."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import sacrebleu
from bert_score import score as bert_score_fn
from rouge_score import rouge_scorer

from modules.answer_utils import compute_exact_match, compute_vqa_soft_accuracy, normalize_answer
from modules.ocr_normalizer import normalize_ocr_text


def levenshtein_distance(a: str, b: str) -> int:
    """Compute Levenshtein edit distance with dynamic programming."""
    if a == b:
        return 0
    if len(a) == 0:
        return len(b)
    if len(b) == 0:
        return len(a)

    dp = np.zeros((len(a) + 1, len(b) + 1), dtype=np.int32)
    dp[:, 0] = np.arange(len(a) + 1)
    dp[0, :] = np.arange(len(b) + 1)

    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )
    return int(dp[len(a), len(b)])


def compute_anls(prediction: str, ground_truth: str, threshold: float = 0.5) -> float:
    """Compute ANLS for one sample."""
    pred = normalize_answer(prediction)
    gt = normalize_answer(ground_truth)

    if not pred and not gt:
        return 1.0
    if not pred or not gt:
        return 0.0

    ed = levenshtein_distance(pred, gt)
    nls = ed / max(len(pred), len(gt))
    score = 1.0 - nls if nls < threshold else 0.0
    return float(max(0.0, score))


def compute_rouge_l(predictions: Sequence[str], references: Sequence[str]) -> float:
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    scores = []
    for pred, ref in zip(predictions, references):
        pred_n = normalize_answer(pred)
        ref_n = normalize_answer(ref)
        result = scorer.score(ref_n, pred_n)
        scores.append(result["rougeL"].fmeasure)
    return float(np.mean(scores) if scores else 0.0)


def compute_bleu(predictions: Sequence[str], references: Sequence[str]) -> Tuple[float, float]:
    pred_norm = [normalize_answer(p) for p in predictions]
    ref_norm = [normalize_answer(r) for r in references]

    bleu1_metric = sacrebleu.metrics.BLEU(
        tokenize="none",
        smooth_method="exp",
        effective_order=True,
        max_ngram_order=1,
    )
    bleu4_metric = sacrebleu.metrics.BLEU(
        tokenize="none",
        smooth_method="exp",
        effective_order=True,
        max_ngram_order=4,
    )
    bleu1 = bleu1_metric.corpus_score(pred_norm, [ref_norm]).score
    bleu4 = bleu4_metric.corpus_score(pred_norm, [ref_norm]).score
    return float(bleu1), float(bleu4)


def compute_bert_score(
    predictions: Sequence[str],
    references: Sequence[str],
    lang: str = "vi",
    model_type: str = "xlm-roberta-large",
    device: Optional[str] = None,
) -> float:
    pred_norm = [normalize_answer(p) for p in predictions]
    ref_norm = [normalize_answer(r) for r in references]

    try:
        _, _, f1 = bert_score_fn(
            pred_norm,
            ref_norm,
            lang=lang,
            model_type=model_type,
            device=device,
            verbose=False,
        )
        return float(f1.mean().item())
    except Exception:
        return 0.0


def compute_ocr_grounding_accuracy(
    predictions: Sequence[str],
    sample_anls: Sequence[float],
    sample_em: Sequence[float],
    ocr_tokens_per_sample: Sequence[Sequence[str]],
    anls_correct_threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute OCR grounding rates for correct-only and all predictions."""
    assert len(predictions) == len(ocr_tokens_per_sample), "OCR tokens list length mismatch"

    grounded_all = 0
    grounded_correct = 0
    correct_total = 0

    for pred, anls, em, ocr_tokens in zip(predictions, sample_anls, sample_em, ocr_tokens_per_sample):
        pred_norm = normalize_answer(pred)
        ocr_norm = {normalize_ocr_text(tok) for tok in ocr_tokens if tok}

        grounded = False
        if pred_norm in ocr_norm:
            grounded = True
        else:
            pred_words = set(pred_norm.split())
            grounded = any(len(pred_words & set(tok.split())) > 0 for tok in ocr_norm)

        if grounded:
            grounded_all += 1

        is_correct = (anls > anls_correct_threshold) or (em >= 1.0)
        if is_correct:
            correct_total += 1
            if grounded:
                grounded_correct += 1

    grounding_all = grounded_all / len(predictions) if predictions else 0.0
    grounding_correct = grounded_correct / correct_total if correct_total else 0.0
    return {
        "ocr_grounding_accuracy_correct": float(grounding_correct),
        "ocr_grounding_accuracy_all": float(grounding_all),
    }


def compute_all_metrics(
    predictions: Sequence[str],
    references: Sequence[str],
    ocr_tokens_per_sample: Optional[Sequence[Sequence[str]]] = None,
    alt_references: Optional[Sequence[Sequence[str]]] = None,
    anls_threshold: float = 0.5,
    bert_score_lang: str = "vi",
    bert_score_model: str = "xlm-roberta-large",
    bert_score_device: Optional[str] = None,
    compute_bert: bool = True,
) -> Dict[str, Any]:
    """Compute full evaluation metrics and per-sample scores."""
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")

    sample_em: List[float] = []
    sample_vqa: List[float] = []
    sample_anls: List[float] = []

    for idx, (pred, ref) in enumerate(zip(predictions, references)):
        em = compute_exact_match(pred, ref)
        if alt_references is not None and idx < len(alt_references) and alt_references[idx]:
            vqa = compute_vqa_soft_accuracy(pred, list(alt_references[idx]))
        else:
            vqa = em
        anls = compute_anls(pred, ref, threshold=anls_threshold)
        sample_em.append(em)
        sample_vqa.append(vqa)
        sample_anls.append(anls)

    rouge_l = compute_rouge_l(predictions, references)
    bleu_1, bleu_4 = compute_bleu(predictions, references)
    bert_f1 = (
        compute_bert_score(
            predictions,
            references,
            lang=bert_score_lang,
            model_type=bert_score_model,
            device=bert_score_device,
        )
        if compute_bert
        else 0.0
    )

    metrics: Dict[str, Any] = {
        "exact_match": float(np.mean(sample_em) if sample_em else 0.0),
        "vqa_soft_accuracy": float(np.mean(sample_vqa) if sample_vqa else 0.0),
        "anls": float(np.mean(sample_anls) if sample_anls else 0.0),
        "rouge_l": float(rouge_l),
        "bleu_1": float(bleu_1),
        "bleu_4": float(bleu_4),
        "bert_score_f1": float(bert_f1),
        "sample_exact_match": sample_em,
        "sample_anls": sample_anls,
    }

    if ocr_tokens_per_sample is None:
        metrics["ocr_grounding_accuracy_correct"] = 0.0
        metrics["ocr_grounding_accuracy_all"] = 0.0
    else:
        metrics.update(
            compute_ocr_grounding_accuracy(
                predictions=predictions,
                sample_anls=sample_anls,
                sample_em=sample_em,
                ocr_tokens_per_sample=ocr_tokens_per_sample,
                anls_correct_threshold=anls_threshold,
            )
        )

    return metrics


if __name__ == "__main__":
    preds = ["đường lê lợi", "số 12"]
    refs = ["đường lê lợi", "số 13"]
    ocr_tokens = [["đường lê lợi", "quận 1"], ["số 12", "quận 3"]]

    result = compute_all_metrics(preds, refs, ocr_tokens_per_sample=ocr_tokens, compute_bert=False)
    print("Computed metrics keys:", sorted(result.keys()))
    print("EM:", result["exact_match"])
    print("ANLS:", result["anls"])
