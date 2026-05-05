"""Zero-shot Qwen2-VL pipeline for OCR-aware Vietnamese VQA (Model B1)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


def build_b1_prompt(question: str, ocr_tokens: List[str]) -> str:
    """Build OCR-aware Vietnamese prompt for zero-shot inference."""
    if ocr_tokens:
        ocr_joined = "; ".join(ocr_tokens)
        return (
            "Hãy đọc các chữ viết trong ảnh và trả lời câu hỏi sau bằng tiếng Việt.\n"
            f"Các từ đọc được từ ảnh (OCR): {ocr_joined}\n"
            f"Câu hỏi: {question}\n"
            "Trả lời ngắn gọn:"
        )
    return (
        "Hãy quan sát ảnh và trả lời câu hỏi sau bằng tiếng Việt.\n"
        f"Câu hỏi: {question}\n"
        "Trả lời ngắn gọn:"
    )


@dataclass
class ZeroShotOutput:
    prediction: str
    latency_sec: float


class ModelBZeroShot:
    """Qwen2-VL zero-shot inference wrapper."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
        torch_dtype: torch.dtype = torch.float16,
        device_map: str = "auto",
    ) -> None:
        self.model_name = model_name
        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            trust_remote_code=True,
        )
        self.model.eval()

    def _build_inputs(self, image: Image.Image, prompt: str) -> dict:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        encoded = self.processor(text=[chat_text], images=[image], return_tensors="pt", padding=True)

        model_device = next(self.model.parameters()).device
        for key, value in encoded.items():
            if hasattr(value, "to"):
                encoded[key] = value.to(model_device)
        return encoded

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        question: str,
        ocr_tokens: Optional[List[str]] = None,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = False,
    ) -> ZeroShotOutput:
        """Run one zero-shot OCR-aware inference sample."""
        start = time.perf_counter()

        prompt = build_b1_prompt(question=question, ocr_tokens=ocr_tokens or [])
        inputs = self._build_inputs(image=image, prompt=prompt)

        generated = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            use_cache=True,
        )
        new_tokens = generated[:, inputs["input_ids"].shape[1] :]
        decoded = self.processor.batch_decode(new_tokens, skip_special_tokens=True)

        latency = time.perf_counter() - start
        prediction = decoded[0].strip() if decoded else ""
        return ZeroShotOutput(prediction=prediction, latency_sec=latency)


if __name__ == "__main__":
    print("ModelBZeroShot smoke test placeholder. Full run requires model weights and GPU.")
