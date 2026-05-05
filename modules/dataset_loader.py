"""Dataset loading and collation utilities for Vietnamese OCR-VQA."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from modules.dataset_format import load_standardized_records


@dataclass
class VQASample:
    """A single OCR-VQA sample."""

    image_id: str
    image_path: str
    question: str
    answer: str
    answers: List[str]
    ocr_tokens: List[Dict[str, Any]]


class OCRVQADataset(Dataset[VQASample]):
    """Dataset class joining split records with OCR cache records."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        images_dir: str,
        ocr_cache_map: Dict[str, List[Dict[str, Any]]],
        transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
    ) -> None:
        self.records = records
        self.images_dir = Path(images_dir)
        self.ocr_cache_map = ocr_cache_map
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_image_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path)
        if candidate.is_absolute() and candidate.exists():
            return candidate
        candidate2 = self.images_dir / raw_path
        if candidate2.exists():
            return candidate2
        return self.images_dir / Path(raw_path).name

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        record = self.records[idx]
        image_id = str(record["image_id"])
        image_path = self._resolve_image_path(str(record["image_path"]))
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found for image_id={image_id}: {image_path}")

        image = Image.open(image_path).convert("RGB")
        if self.transform is None:
            image_np = np.asarray(image, dtype=np.float32) / 255.0
            image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).contiguous()
        else:
            image_tensor = self.transform(image)

        sample = VQASample(
            image_id=image_id,
            image_path=str(image_path),
            question=str(record["question"]),
            answer=str(record["answer"]),
            answers=[str(x) for x in record.get("answers", [record["answer"]])],
            ocr_tokens=self.ocr_cache_map.get(image_id, []),
        )

        return {
            "image_id": sample.image_id,
            "image_path": sample.image_path,
            "image": image_tensor,
            "question": sample.question,
            "answer": sample.answer,
            "all_answers": sample.answers,
            "ocr_tokens": sample.ocr_tokens,
        }


class VQACollator:
    """Collate function for OCR-VQA with tensor padding and masks."""

    def __init__(
        self,
        tokenizer: Optional[PreTrainedTokenizerBase] = None,
        tokenizer_name: str = "vinai/phobert-base",
        max_question_len: int = 64,
        max_ocr_tokens: int = 20,
    ) -> None:
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_question_len = max_question_len
        self.max_ocr_tokens = max_ocr_tokens

    @staticmethod
    def _pad_images(images: List[torch.Tensor]) -> torch.Tensor:
        """Pad images to max height and width in mini-batch."""
        max_h = max(img.shape[1] for img in images)
        max_w = max(img.shape[2] for img in images)
        padded = []
        for img in images:
            c, h, w = img.shape
            canvas = torch.zeros((c, max_h, max_w), dtype=img.dtype)
            canvas[:, :h, :w] = img
            padded.append(canvas)
        return torch.stack(padded, dim=0)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        images = [item["image"] for item in batch]
        image_tensor = self._pad_images(images)

        questions = [item["question"] for item in batch]
        encoded_q = self.tokenizer(
            questions,
            padding=True,
            truncation=True,
            max_length=self.max_question_len,
            return_tensors="pt",
        )

        bsz = len(batch)
        ocr_text_ids = torch.zeros((bsz, self.max_ocr_tokens), dtype=torch.long)
        ocr_bboxes = torch.zeros((bsz, self.max_ocr_tokens, 4), dtype=torch.float32)
        ocr_conf = torch.zeros((bsz, self.max_ocr_tokens), dtype=torch.float32)
        ocr_mask = torch.zeros((bsz, self.max_ocr_tokens), dtype=torch.bool)

        for b_idx, item in enumerate(batch):
            tokens = item["ocr_tokens"][: self.max_ocr_tokens]
            for t_idx, token_info in enumerate(tokens):
                token_text = str(token_info.get("text", "")).strip() or "<unk>"
                token_ids = self.tokenizer(token_text, add_special_tokens=False)["input_ids"]
                first_subword = token_ids[0] if token_ids else self.tokenizer.unk_token_id
                ocr_text_ids[b_idx, t_idx] = int(first_subword)

                bbox = token_info.get("bbox", [0.0, 0.0, 0.0, 0.0])
                if len(bbox) != 4:
                    bbox = [0.0, 0.0, 0.0, 0.0]
                ocr_bboxes[b_idx, t_idx] = torch.tensor([float(v) for v in bbox], dtype=torch.float32)

                ocr_conf[b_idx, t_idx] = float(token_info.get("confidence", 0.0))
                ocr_mask[b_idx, t_idx] = True

        return {
            "image": image_tensor,
            "question_input_ids": encoded_q["input_ids"],
            "question_attention_mask": encoded_q["attention_mask"],
            "ocr_text_ids": ocr_text_ids,
            "ocr_bboxes": ocr_bboxes,
            "ocr_confidence": ocr_conf,
            "ocr_attention_mask": ocr_mask,
            "answers": [item["answer"] for item in batch],
            "all_answers": [item.get("all_answers", [item["answer"]]) for item in batch],
            "questions": questions,
            "image_ids": [item["image_id"] for item in batch],
            "image_paths": [item["image_path"] for item in batch],
        }


def _load_json_records(path: str, sample_limit: Optional[int] = None) -> List[Dict[str, Any]]:
    return load_standardized_records(path, sample_limit=sample_limit)


def _load_ocr_cache(path: str) -> Dict[str, List[Dict[str, Any]]]:
    cache_map: Dict[str, List[Dict[str, Any]]] = {}
    cache_file = Path(path)
    if not cache_file.exists():
        return cache_map

    with cache_file.open("r", encoding="utf-8") as f:
        for line in f:
            row = line.strip()
            if not row:
                continue
            payload = json.loads(row)
            cache_map[str(payload["image_id"])] = payload.get("ocr_tokens", [])
    return cache_map


def load_split_datasets(
    dataset_cfg: Dict[str, Any],
    ocr_cfg: Dict[str, Any],
    transform: Optional[Callable[[Image.Image], torch.Tensor]] = None,
) -> Dict[str, OCRVQADataset]:
    """Load train/dev/test datasets from split JSON + OCR cache."""
    train_records = _load_json_records(dataset_cfg["train_json"], sample_limit=dataset_cfg.get("train_sample_limit"))
    dev_records = _load_json_records(dataset_cfg["dev_json"], sample_limit=dataset_cfg.get("val_sample_limit"))
    test_records = _load_json_records(dataset_cfg["test_json"], sample_limit=dataset_cfg.get("test_sample_limit"))

    ocr_train = _load_ocr_cache(ocr_cfg["cache_file_train"])
    ocr_dev = _load_ocr_cache(ocr_cfg["cache_file_dev"])
    ocr_test = _load_ocr_cache(ocr_cfg["cache_file_test"])

    return {
        "train": OCRVQADataset(train_records, dataset_cfg["images_dir"], ocr_train, transform),
        "dev": OCRVQADataset(dev_records, dataset_cfg["images_dir"], ocr_dev, transform),
        "test": OCRVQADataset(test_records, dataset_cfg["images_dir"], ocr_test, transform),
    }


def build_dataloaders(
    datasets: Dict[str, OCRVQADataset],
    collator: VQACollator,
    batch_size: int,
    num_workers: int = 2,
) -> Dict[str, DataLoader]:
    """Build train/dev/test dataloaders with shared collate function."""
    pin_memory = torch.cuda.is_available()
    persistent_workers = num_workers > 0

    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        ),
        "dev": DataLoader(
            datasets["dev"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collator,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        ),
    }


if __name__ == "__main__":
    smoke_dataset_cfg = {
        "images_dir": "dataset/images",
        "train_json": "dataset/train.json",
        "dev_json": "dataset/dev.json",
        "test_json": "dataset/test.json",
        "train_sample_limit": 2,
        "val_sample_limit": 2,
        "test_sample_limit": 2,
    }
    smoke_ocr_cfg = {
        "cache_file_train": "data/ocr_cache/train_ocr.jsonl",
        "cache_file_dev": "data/ocr_cache/dev_ocr.jsonl",
        "cache_file_test": "data/ocr_cache/test_ocr.jsonl",
    }

    datasets = load_split_datasets(smoke_dataset_cfg, smoke_ocr_cfg)
    print("Dataset sizes:", {k: len(v) for k, v in datasets.items()})
