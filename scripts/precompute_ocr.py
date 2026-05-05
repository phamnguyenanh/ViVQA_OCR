"""Precompute OCR cache files for train/dev/test splits using PaddleOCR + VietOCR."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.config_loader import load_configs, render_config, to_plain_dict
from modules.dataset_format import load_standardized_records
from modules.logger import get_default_log_path, setup_logger
from modules.ocr_normalizer import normalize_ocr_text
from modules.runtime_utils import resolve_config_paths, resolve_project_path


def _load_records(path: str, sample_limit: Optional[int]) -> List[Dict[str, Any]]:
    return load_standardized_records(path, sample_limit=sample_limit)


def _extract_points(det_item: Any) -> Optional[List[List[float]]]:
    if isinstance(det_item, list) and len(det_item) == 4 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in det_item):
        return [[float(p[0]), float(p[1])] for p in det_item]
    if hasattr(det_item, "tolist"):
        try:
            as_list = det_item.tolist()
            if isinstance(as_list, list) and len(as_list) == 4 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in as_list):
                return [[float(p[0]), float(p[1])] for p in as_list]
        except Exception:
            pass
    if isinstance(det_item, dict) and "points" in det_item:
        pts = det_item["points"]
        if isinstance(pts, list) and len(pts) == 4:
            return [[float(p[0]), float(p[1])] for p in pts]
    return None


def _to_python_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        try:
            out = value.tolist()
            if isinstance(out, list):
                return out
        except Exception:
            return []
    return []


def _iter_paddle_result_containers(results: Any) -> List[Any]:
    """Normalize PaddleOCR result containers across 2.x/3.x variants."""
    if results is None:
        return []
    if isinstance(results, list):
        return results
    if isinstance(results, dict):
        return [results]
    # PaddleOCR 3.x can return custom objects with .res / __dict__
    if hasattr(results, "res"):
        return [getattr(results, "res")]
    if hasattr(results, "__dict__"):
        return [results.__dict__]
    return []


def _extract_detection_triplets(container: Any) -> List[Tuple[List[List[float]], str, float]]:
    """
    Return (quad_points, text, score) triplets from heterogeneous PaddleOCR outputs.
    Supports nested dict/object formats seen across PaddleOCR releases.
    """
    triplets: List[Tuple[List[List[float]], str, float]] = []

    # PaddleOCR 3.x result object can behave like a dict without being one.
    if not hasattr(container, "get"):
        if hasattr(container, "__dict__"):
            container = container.__dict__
        else:
            return triplets

    if "res" in container and isinstance(container["res"], dict):
        container = container["res"]

    polys = _to_python_list(container.get("dt_polys") or container.get("rec_polys"))
    texts = _to_python_list(container.get("rec_texts"))
    scores = _to_python_list(container.get("rec_scores"))
    if polys and texts and scores:
        for poly, text_val, score_val in zip(polys, texts, scores):
            pts = _extract_points(poly)
            if pts is None:
                continue
            try:
                triplets.append((pts, str(text_val), float(score_val)))
            except Exception:
                continue

    rec_text = container.get("rec_text")
    rec_score = container.get("rec_score")
    dt_poly = container.get("dt_poly") or container.get("rec_poly")
    if rec_text is not None and rec_score is not None and dt_poly is not None:
        pts = _extract_points(dt_poly)
        if pts is not None:
            try:
                triplets.append((pts, str(rec_text), float(rec_score)))
            except Exception:
                pass

    rec_boxes = _to_python_list(container.get("rec_boxes"))
    if rec_boxes and texts:
        for box, text_val, score_val in zip(rec_boxes, texts, scores if scores else [1.0] * len(texts)):
            pts = _extract_points(box)
            if pts is None:
                continue
            try:
                triplets.append((pts, str(text_val), float(score_val)))
            except Exception:
                continue

    return triplets


def _points_to_xyxy(points: List[List[float]]) -> List[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]


def _normalize_bbox_xyxy(bbox: List[float], width: int, height: int) -> List[float]:
    x1, y1, x2, y2 = bbox
    w = max(width, 1)
    h = max(height, 1)
    return [
        max(0.0, min(1.0, x1 / w)),
        max(0.0, min(1.0, y1 / h)),
        max(0.0, min(1.0, x2 / w)),
        max(0.0, min(1.0, y2 / h)),
    ]


def _crop_region(image_bgr: np.ndarray, bbox: List[float]) -> Optional[np.ndarray]:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1i = max(0, min(w - 1, int(round(x1))))
    y1i = max(0, min(h - 1, int(round(y1))))
    x2i = max(0, min(w, int(round(x2))))
    y2i = max(0, min(h, int(round(y2))))
    if x2i <= x1i or y2i <= y1i:
        return None
    crop = image_bgr[y1i:y2i, x1i:x2i]
    if crop.size == 0:
        return None
    return crop


def _line_aware_sort(tokens: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not tokens:
        return tokens

    heights = [max(1e-6, float(t["bbox"][3] - t["bbox"][1])) for t in tokens]
    line_height = float(np.mean(heights))

    tokens_sorted_y = sorted(tokens, key=lambda t: ((t["bbox"][1] + t["bbox"][3]) / 2.0, t["bbox"][0]))
    lines: List[List[Dict[str, Any]]] = []
    line_centers: List[float] = []

    for token in tokens_sorted_y:
        y_center = (token["bbox"][1] + token["bbox"][3]) / 2.0
        placed = False
        for idx, center in enumerate(line_centers):
            if abs(y_center - center) <= line_height * 0.6:
                lines[idx].append(token)
                line_centers[idx] = (line_centers[idx] * (len(lines[idx]) - 1) + y_center) / len(lines[idx])
                placed = True
                break
        if not placed:
            lines.append([token])
            line_centers.append(y_center)

    ordered: List[Dict[str, Any]] = []
    for _, line in sorted(zip(line_centers, lines), key=lambda x: x[0]):
        ordered.extend(sorted(line, key=lambda t: t["bbox"][0]))
    return ordered


def _select_top_k_with_order(tokens: List[Dict[str, Any]], max_k: int) -> List[Dict[str, Any]]:
    if len(tokens) <= max_k:
        return tokens
    scored = [(idx, float(tok.get("confidence", 0.0))) for idx, tok in enumerate(tokens)]
    keep_idx = {idx for idx, _ in sorted(scored, key=lambda x: x[1], reverse=True)[:max_k]}
    return [tok for idx, tok in enumerate(tokens) if idx in keep_idx]


class OCRPrecomputer:
    """OCR precompute pipeline with Paddle detection + VietOCR recognition."""

    def __init__(self, cfg: Dict[str, Any], logger_name: str = "ocr_precompute") -> None:
        self.cfg = cfg
        self.logger = setup_logger(logger_name, get_default_log_path(logger_name))
        self.max_tokens = int(cfg["ocr"]["max_ocr_tokens"])
        self.conf_threshold = float(cfg["ocr"]["confidence_threshold"])
        self.pre_ocr_size = 512

        from paddleocr import PaddleOCR
        from vietocr.tool.config import Cfg
        from vietocr.tool.predictor import Predictor

        self.logger.info("Initializing PaddleOCR full pipeline (speed-optimized)")
        self.ocr_engine = PaddleOCR(
            lang=cfg["ocr"]["lang"],
            enable_mkldnn=False,                  # Avoid oneDNN crash on Windows/CPU
            use_doc_orientation_classify=False,    # Skip doc orientation detection
            use_doc_unwarping=False,                # Skip doc unwarping
            use_textline_orientation=False,         # Skip textline orientation
        )

        self.logger.info("Initializing VietOCR recognizer")
        viet_cfg = Cfg.load_config_from_name(cfg["ocr"]["vietocr_model"])
        viet_cfg["cnn"]["pretrained"] = False
        viet_cfg["predictor"]["beamsearch"] = False
        viet_cfg["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.recognizer = Predictor(viet_cfg)

    def _resize_for_ocr(self, image_bgr: np.ndarray) -> np.ndarray:
        """Resize to fixed square 512x512 before OCR for speed consistency."""
        return cv2.resize(image_bgr, (self.pre_ocr_size, self.pre_ocr_size), interpolation=cv2.INTER_LINEAR)

    def _run_ocr_engine(self, image_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """Run PaddleOCR 3.x full pipeline to get boxes + text + scores."""
        detections: List[Dict[str, Any]] = []
        try:
            results = self.ocr_engine.predict(image_bgr)
            for res in _iter_paddle_result_containers(results):
                for pts, text_val, score_val in _extract_detection_triplets(res):
                    detections.append(
                        {
                            "pts": pts,
                            "paddle_text": text_val,
                            "paddle_score": score_val,
                        }
                    )
        except Exception as exc:
            self.logger.warning("PaddleOCR predict failed: %s", repr(exc))
        return detections

    def _run_primary(self, image_bgr: np.ndarray) -> Tuple[List[Dict[str, Any]], bool, str]:
        """Use PaddleOCR for detection and VietOCR for recognition only."""
        h, w = image_bgr.shape[:2]
        detections = self._run_ocr_engine(image_bgr)
        tokens: List[Dict[str, Any]] = []

        for det in detections:
            pts = det["pts"]
            bbox = _points_to_xyxy(pts)
            crop_bgr = _crop_region(image_bgr, bbox)

            # VietOCR recognition on cropped regions.
            vietocr_text = None
            if crop_bgr is not None:
                try:
                    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
                    crop_img = Image.fromarray(crop_rgb)
                    pred_text = self.recognizer.predict(crop_img)
                    if pred_text and str(pred_text).strip():
                        vietocr_text = normalize_ocr_text(str(pred_text))
                except Exception:
                    pass

            if not vietocr_text:
                continue

            text = vietocr_text
            conf = float(det["paddle_score"])
            if not text or conf < self.conf_threshold:
                continue

            tokens.append({
                "text": text,
                "bbox": _normalize_bbox_xyxy(bbox, w, h),
                "confidence": conf,
            })

        tokens = _line_aware_sort(tokens)
        tokens = _select_top_k_with_order(tokens, self.max_tokens)
        return tokens, False, ""

    def process_image(self, image_id: str, image_path: str) -> Tuple[List[Dict[str, Any]], bool]:
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            self.logger.warning("Failed to read image: image_id=%s path=%s", image_id, image_path)
            return [], False

        image_bgr = self._resize_for_ocr(image_bgr)
        tokens, used_fallback, reason = self._run_primary(image_bgr)
        return tokens, used_fallback


def _collect_split_records(dataset_cfg: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    train = _load_records(dataset_cfg["train_json"], dataset_cfg.get("train_sample_limit"))
    dev = _load_records(dataset_cfg["dev_json"], dataset_cfg.get("val_sample_limit"))
    test = _load_records(dataset_cfg["test_json"], dataset_cfg.get("test_sample_limit"))
    return {"train": train, "dev": dev, "test": test}


def _resolve_image_path(images_dir: str, raw_path: str) -> Path:
    p = Path(raw_path)
    if p.is_absolute() and p.exists():
        return p
    p2 = Path(images_dir) / raw_path
    if p2.exists():
        return p2
    return Path(images_dir) / Path(raw_path).name


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_precompute(config_paths: List[str]) -> None:
    cfg = load_configs(
        config_paths,
        required_fields=[
            "dataset.images_dir",
            "dataset.train_json",
            "dataset.dev_json",
            "dataset.test_json",
            "ocr.cache_file_train",
            "ocr.cache_file_dev",
            "ocr.cache_file_test",
            "ocr.max_ocr_tokens",
            "ocr.confidence_threshold",
            "ocr.vietocr_model",
            "ocr.lang",
            "training.seed",
        ],
        seed_key_candidates=["training.seed"],
    )
    cfg_dict = resolve_config_paths(to_plain_dict(cfg))

    logger = setup_logger("precompute_ocr", get_default_log_path("precompute_ocr"))
    logger.info("Loaded OCR precompute config successfully")
    logger.info("Config:\n%s", render_config(cfg))
    logger.info("Resolved dataset root: %s", cfg_dict["dataset"]["root_dir"])

    try:
        pipeline = OCRPrecomputer(cfg_dict)
        split_records = _collect_split_records(cfg_dict["dataset"])

        split_to_cache_path = {
            "train": Path(cfg_dict["ocr"]["cache_file_train"]),
            "dev": Path(cfg_dict["ocr"]["cache_file_dev"]),
            "test": Path(cfg_dict["ocr"]["cache_file_test"]),
        }

        total_images = 0
        zero_token_images = 0
        total_tokens = 0
        total_conf = 0.0
        fallback_count = 0

        for split_name, records in split_records.items():
            logger.info("Processing split=%s records=%d", split_name, len(records))
            unique_images: Dict[str, str] = {}
            for row in records:
                image_id = str(row["image_id"])
                image_path = str(_resolve_image_path(cfg_dict["dataset"]["images_dir"], str(row["image_path"])))
                unique_images[image_id] = image_path

            output_rows: List[Dict[str, Any]] = []
            for image_id, image_path in tqdm(unique_images.items(), desc=f"OCR {split_name}"):
                tokens, used_fallback = pipeline.process_image(image_id, image_path)
                if used_fallback:
                    fallback_count += 1

                if len(tokens) == 0:
                    zero_token_images += 1
                total_images += 1
                total_tokens += len(tokens)
                total_conf += sum(float(t.get("confidence", 0.0)) for t in tokens)

                output_rows.append(
                    {
                        "image_id": image_id,
                        "ocr_tokens": tokens,
                    }
                )

            _write_jsonl(split_to_cache_path[split_name], output_rows)
            logger.info("Saved split=%s OCR cache to %s", split_name, split_to_cache_path[split_name])

        avg_tokens = (total_tokens / total_images) if total_images else 0.0
        avg_conf = (total_conf / total_tokens) if total_tokens else 0.0
        logger.info(
            "OCR summary | total_images=%d | zero_token_images=%d | avg_tokens=%.4f | avg_conf=%.4f | fallback_count=%d",
            total_images,
            zero_token_images,
            avg_tokens,
            avg_conf,
            fallback_count,
        )
        if total_images > 0 and zero_token_images == total_images:
            raise RuntimeError(
                "OCR collapse detected: zero tokens for all images. "
                "This usually means PaddleOCR output format changed or OCR parser failed."
            )
    except Exception as exc:
        logger.error("OCR precompute failed: %s", repr(exc))
        logger.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Precompute OCR cache files for OCR-VQA.")
    parser.add_argument(
        "--config_paths",
        nargs="+",
        default=["configs/dataset.yaml", "configs/ocr.yaml", "configs/training_a.yaml"],
        help="YAML config paths to merge in order.",
    )
    args = parser.parse_args()
    run_precompute(args.config_paths)
