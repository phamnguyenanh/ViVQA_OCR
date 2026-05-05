"""QLoRA wrapper for Qwen2-VL-2B-Instruct (Model B2)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration


def build_b2_prompt(question: str, ocr_tokens: List[str]) -> str:
    """Build Vietnamese supervised prompt for B2 training."""
    if ocr_tokens:
        return (
            "Bạn là trợ lý OCR-VQA tiếng Việt. Trả lời thật ngắn gọn, chỉ nêu đáp án.\n"
            "Hãy quan sát ảnh và đọc chữ trong ảnh trước khi trả lời.\n"
            f"OCR: {'; '.join(ocr_tokens)}\n"
            f"Câu hỏi: {question}\n"
            "Câu trả lời:"
        )
    return (
        "Bạn là trợ lý OCR-VQA tiếng Việt. Trả lời thật ngắn gọn, chỉ nêu đáp án.\n"
        "Hãy quan sát ảnh và trả lời câu hỏi sau bằng tiếng Việt.\n"
        f"Câu hỏi: {question}\n"
        "Câu trả lời:"
    )


@dataclass
class QLoRAConfig:
    """Typed configuration for B2 LoRA adapters."""

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "v_proj",
        "k_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    task_type: str = "CAUSAL_LM"


class ModelBQLoRA:
    """Qwen2-VL QLoRA model wrapper for supervised fine-tuning and inference."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
        lora_cfg: Optional[Dict[str, Any]] = None,
        quant_cfg: Optional[Dict[str, Any]] = None,
        gradient_checkpointing: bool = True,
        device_map: Optional[Any] = None,
        adapter_path: Optional[str] = None,
        train_mode: bool = True,
    ) -> None:
        self.model_name = model_name

        qcfg = quant_cfg or {}
        compute_dtype_name = str(qcfg.get("bnb_4bit_compute_dtype", "float16")).lower()
        compute_dtype = torch.bfloat16 if compute_dtype_name in {"bfloat16", "bf16"} else torch.float16
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=bool(qcfg.get("load_in_4bit", True)),
            bnb_4bit_quant_type=str(qcfg.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=bool(qcfg.get("bnb_4bit_use_double_quant", True)),
        )

        self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

        self.base_model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            quantization_config=bnb_cfg,
            torch_dtype=compute_dtype,
            device_map=device_map,
            trust_remote_code=True,
        )

        if train_mode:
            self.base_model = prepare_model_for_kbit_training(self.base_model)
            self.base_model.config.use_cache = False

        if adapter_path is not None:
            adapter_p = Path(adapter_path)
            if not adapter_p.exists():
                raise FileNotFoundError(f"Adapter path not found: {adapter_path}")
            self.model = PeftModel.from_pretrained(self.base_model, str(adapter_p), is_trainable=train_mode)
        else:
            lcfg = QLoRAConfig(**(lora_cfg or {}))
            peft_cfg = LoraConfig(
                r=lcfg.r,
                lora_alpha=lcfg.lora_alpha,
                lora_dropout=lcfg.lora_dropout,
                target_modules=list(lcfg.target_modules),
                task_type=lcfg.task_type,
                bias="none",
            )
            self.model = get_peft_model(self.base_model, peft_cfg)

        if gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        if train_mode:
            self.model.train()
        else:
            self.model.eval()

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    def _apply_chat_template(self, image: Image.Image, prompt_text: str, answer: Optional[str], add_generation_prompt: bool) -> str:
        content = [
            {"type": "image"},
            {"type": "text", "text": prompt_text},
        ]
        messages: List[Dict[str, Any]] = [{"role": "user", "content": content}]

        if answer is not None:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})

        return self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    def encode_supervised_batch(
        self,
        images: List[Image.Image],
        questions: List[str],
        answers: List[str],
        ocr_tokens_batch: List[List[str]],
        max_seq_len: int = 512,
    ) -> Dict[str, torch.Tensor]:
        """Encode a supervised mini-batch for QLoRA fine-tuning.

        Label masking uses text-only tokenization (no image re-encoding) to
        avoid doubling peak VRAM.
        """
        full_texts: List[str] = []
        prompt_texts: List[str] = []
        for image, question, answer, ocr_tokens in zip(images, questions, answers, ocr_tokens_batch):
            prompt = build_b2_prompt(question=question, ocr_tokens=ocr_tokens)
            prompt_texts.append(self._apply_chat_template(image, prompt, answer=None, add_generation_prompt=True))
            full_texts.append(self._apply_chat_template(image, prompt, answer=answer, add_generation_prompt=False))

        encoded = self.processor(
            text=full_texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_seq_len,
        )

        labels = encoded["input_ids"].clone()
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        # Mask prompt tokens using text-only tokenization (no images = no VRAM)
        for i, prompt_text in enumerate(prompt_texts):
            prompt_ids = self.tokenizer(
                prompt_text,
                return_tensors="pt",
                padding=False,
                truncation=True,
                max_length=max_seq_len,
            )["input_ids"]
            prompt_len = min(prompt_ids.shape[1], labels.shape[1])
            labels[i, :prompt_len] = -100

        encoded["labels"] = labels
        return encoded

    @torch.no_grad()
    def generate(
        self,
        image: Image.Image,
        question: str,
        ocr_tokens: Optional[List[str]] = None,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_p: float = 1.0,
        do_sample: bool = False,
    ) -> Dict[str, Any]:
        """Run inference using fine-tuned adapters."""
        start = time.perf_counter()
        prompt = build_b2_prompt(question=question, ocr_tokens=ocr_tokens or [])
        chat_text = self._apply_chat_template(image, prompt, answer=None, add_generation_prompt=True)

        encoded = self.processor(text=[chat_text], images=[image], return_tensors="pt")
        model_device = next(self.model.parameters()).device
        encoded = {k: v.to(model_device) if hasattr(v, "to") else v for k, v in encoded.items()}

        generated = self.model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            use_cache=True,
        )
        new_tokens = generated[:, encoded["input_ids"].shape[1] :]
        prediction = self.processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
        latency = time.perf_counter() - start
        return {"prediction": prediction, "latency_sec": latency}

    def save_adapter(self, output_dir: str) -> None:
        """Save LoRA adapter weights and processor assets."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out))
        self.processor.save_pretrained(str(out))

    def print_trainable_parameters(self) -> None:
        if hasattr(self.model, "print_trainable_parameters"):
            self.model.print_trainable_parameters()


if __name__ == "__main__":
    print("ModelBQLoRA smoke test placeholder. Full run requires GPU and model weights.")
