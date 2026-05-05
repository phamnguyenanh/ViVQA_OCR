"""Tokenizer utilities for PhoBERT-based OCR-VQA models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase


SPECIAL_ANSWER_TOKENS = ["<pad>", "<sos>", "<eos>", "<unk>"]


@dataclass
class AnswerVocab:
    """Closed-set answer vocabulary mapping."""

    token_to_id: Dict[str, int]
    id_to_token: Dict[int, str]

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<pad>"]

    @property
    def sos_id(self) -> int:
        return self.token_to_id["<sos>"]

    @property
    def eos_id(self) -> int:
        return self.token_to_id["<eos>"]

    @property
    def unk_id(self) -> int:
        return self.token_to_id["<unk>"]

    def encode_answer(self, text: str, max_len: int) -> List[int]:
        tokens = text.strip().split()
        ids = [self.sos_id]
        for token in tokens[: max_len - 2]:
            ids.append(self.token_to_id.get(token, self.unk_id))
        ids.append(self.eos_id)
        while len(ids) < max_len:
            ids.append(self.pad_id)
        return ids

    def decode_answer(self, ids: List[int]) -> str:
        tokens: List[str] = []
        for idx in ids:
            tok = self.id_to_token.get(int(idx), "<unk>")
            if tok in {"<pad>", "<sos>"}:
                continue
            if tok == "<eos>":
                break
            tokens.append(tok)
        return " ".join(tokens)


def load_phobert_tokenizer(model_name: str = "vinai/phobert-base") -> PreTrainedTokenizerBase:
    """Load shared PhoBERT tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return tokenizer


def tokenize_questions(
    questions: List[str],
    tokenizer: PreTrainedTokenizerBase,
    max_question_len: int = 64,
) -> Dict[str, torch.Tensor]:
    """Tokenize question strings for the text encoder."""
    encoded = tokenizer(
        questions,
        max_length=max_question_len,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
    }


def tokenize_ocr_token_first_subword(token_text: str, tokenizer: PreTrainedTokenizerBase) -> int:
    """Encode OCR token and return first subword id."""
    input_ids = tokenizer(token_text, add_special_tokens=False)["input_ids"]
    if not input_ids:
        return int(tokenizer.unk_token_id)
    return int(input_ids[0])


def build_answer_vocab_from_answers(
    answers: Iterable[str],
    min_freq: int = 1,
    special_tokens: List[str] | None = None,
) -> AnswerVocab:
    """Build answer vocabulary from training answers."""
    token_counts: Dict[str, int] = {}
    for ans in answers:
        for tok in ans.strip().split():
            token_counts[tok] = token_counts.get(tok, 0) + 1

    vocab_tokens = list(special_tokens or SPECIAL_ANSWER_TOKENS)
    for token, count in sorted(token_counts.items(), key=lambda x: (-x[1], x[0])):
        if count >= min_freq and token not in vocab_tokens:
            vocab_tokens.append(token)

    token_to_id = {t: i for i, t in enumerate(vocab_tokens)}
    id_to_token = {i: t for t, i in token_to_id.items()}
    return AnswerVocab(token_to_id=token_to_id, id_to_token=id_to_token)


def save_answer_vocab(vocab: AnswerVocab, path: str) -> None:
    """Save answer vocabulary to JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "token_to_id": vocab.token_to_id,
        "id_to_token": {str(k): v for k, v in vocab.id_to_token.items()},
    }
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def load_answer_vocab(path: str) -> AnswerVocab:
    """Load answer vocabulary from JSON file."""
    with Path(path).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    token_to_id = {str(k): int(v) for k, v in payload["token_to_id"].items()}
    id_to_token = {int(k): str(v) for k, v in payload["id_to_token"].items()}
    return AnswerVocab(token_to_id=token_to_id, id_to_token=id_to_token)


if __name__ == "__main__":
    tokenizer = load_phobert_tokenizer()
    batch = tokenize_questions(["Biển báo này ghi gì?", "Địa chỉ ở đâu?"], tokenizer)
    print("Question input shape:", tuple(batch["input_ids"].shape))

    vocab = build_answer_vocab_from_answers(["hà nội", "đà nẵng", "hà nội"], min_freq=1)
    print("Vocab size:", len(vocab.token_to_id))
    print("Encoded answer:", vocab.encode_answer("hà nội", max_len=6))
