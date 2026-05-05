"""Reusable OCR pipeline utilities for offline cache and live demo fallback."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from modules.ocr_normalizer import normalize_ocr_text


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
    if results is None:
        return []
    if isinstance(results, list):
        return results
    if isinstance(results, dict):
        return [results]
    if hasattr(results, "res"):
        return [getattr(results, "res")]
    if hasattr(results, "__dict__"):
        return [results.__dict__]
    return []


def _extract_detection_triplets(container: Any) -> List[tuple[List[List[float]], str, float]]:
    triplets: List[tuple[List[List[float]], str, float]] = []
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
            triplets.append(([[float(p[0]), float(p[1])] for p in poly], str(text_val), float(score_val)))
        return triplets

    rec_text = container.get("rec_text")
    rec_score = container.get("rec_score")
    dt_poly = container.get("dt_poly") or container.get("rec_poly")
    if rec_text is not None and rec_score is not None and dt_poly is not None:
        pts = OCRPipeline._extract_points(dt_poly)
        if pts is not None:
            triplets.append((pts, str(rec_text), float(rec_score)))
    return triplets


class OCRPipeline:
    """PaddleOCR detector + VietOCR recognizer pipeline for single-image inference."""

    def __init__(self, lang: str = "vi", confidence_threshold: float = 0.5, max_ocr_tokens: int = 20) -> None:
        self.lang = lang
        self.confidence_threshold = confidence_threshold
        self.max_ocr_tokens = max_ocr_tokens
        self.pre_ocr_size = 512

        from paddleocr import PaddleOCR
        from vietocr.tool.config import Cfg
        from vietocr.tool.predictor import Predictor

        # PaddleOCR 3.x: full pipeline (speed-optimized: skip doc preprocessing)
        self.ocr_engine = PaddleOCR(
            lang=lang,
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

        cfg = Cfg.load_config_from_name("vgg_transformer")
        cfg["cnn"]["pretrained"] = False
        cfg["predictor"]["beamsearch"] = False
        cfg["device"] = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.recognizer = Predictor(cfg)

    @staticmethod
    def _points_to_xyxy(points: List[List[float]]) -> List[float]:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return [float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))]

    @staticmethod
    def _extract_points(item: Any) -> Optional[List[List[float]]]:
        if isinstance(item, list) and len(item) == 4:
            return [[float(p[0]), float(p[1])] for p in item]
        if hasattr(item, "tolist"):
            try:
                as_list = item.tolist()
                if isinstance(as_list, list) and len(as_list) == 4:
                    return [[float(p[0]), float(p[1])] for p in as_list]
            except Exception:
                pass
        if isinstance(item, dict) and "points" in item:
            return [[float(p[0]), float(p[1])] for p in item["points"]]
        return None

    def _normalize_bbox(self, bbox: List[float], width: int, height: int) -> List[float]:
        x1, y1, x2, y2 = bbox
        return [
            max(0.0, min(1.0, x1 / max(1, width))),
            max(0.0, min(1.0, y1 / max(1, height))),
            max(0.0, min(1.0, x2 / max(1, width))),
            max(0.0, min(1.0, y2 / max(1, height))),
        ]

    def _crop(self, img: np.ndarray, bbox: List[float]) -> Optional[np.ndarray]:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = img[y1:y2, x1:x2]
        return crop if crop.size > 0 else None

    def _resize_for_ocr(self, img: np.ndarray) -> np.ndarray:
        return cv2.resize(img, (self.pre_ocr_size, self.pre_ocr_size), interpolation=cv2.INTER_LINEAR)

    def run_on_image(self, image_path: str) -> List[Dict[str, Any]]:
        """Run OCR pipeline on a single image path."""
        img = cv2.imread(image_path)
        if img is None:
            return []

        img = self._resize_for_ocr(img)
        h, w = img.shape[:2]
        tokens: List[Dict[str, Any]] = []

        # Run full PaddleOCR pipeline to get detections
        try:
            results = self.ocr_engine.predict(image_path)
            for res in _iter_paddle_result_containers(results):
                for pts, paddle_text, paddle_score in _extract_detection_triplets(res):
                    if len(pts) != 4:
                        continue
                    bbox = self._points_to_xyxy(pts)

                    # Try VietOCR recognition on the cropped region
                    vietocr_text = None
                    crop = self._crop(img, bbox)
                    if crop is not None:
                        try:
                            pred = self.recognizer.predict(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                            if pred and str(pred).strip():
                                vietocr_text = normalize_ocr_text(str(pred))
                        except Exception:
                            pass

                    if not vietocr_text:
                        continue
                    text = vietocr_text
                    conf = float(paddle_score)

                    if not text or conf < self.confidence_threshold:
                        continue
                    tokens.append({
                        "text": text,
                        "bbox": self._normalize_bbox(bbox, w, h),
                        "confidence": conf,
                    })
        except Exception:
            pass

        tokens = sorted(tokens, key=lambda t: (-float(t["confidence"]), t["bbox"][1], t["bbox"][0]))
        return tokens[: self.max_ocr_tokens]


def load_ocr_cache_file(cache_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """Load OCR cache JSONL into image_id keyed dictionary."""
    cache: Dict[str, List[Dict[str, Any]]] = {}
    p = Path(cache_path)
    if not p.exists():
        return cache
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            cache[str(row["image_id"])] = row.get("ocr_tokens", [])
    return cache


if __name__ == "__main__":
    print("OCR pipeline smoke test placeholder. Full test requires PaddleOCR and VietOCR installations.")
