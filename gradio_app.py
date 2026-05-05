"""Gradio demo application for Vietnamese OCR-VQA models."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import torch
from PIL import Image

from models.model_a1 import ModelA1
from models.model_a2 import ModelA2
from models.model_b_qlora import ModelBQLoRA
from models.model_b_zeroshot import ModelBZeroShot
from modules.answer_utils import normalize_answer
from modules.config_loader import load_configs, to_plain_dict
from modules.ocr_pipeline import OCRPipeline
from modules.preprocessor import DirectionAPreprocessor
from modules.runtime_utils import resolve_config_paths, resolve_project_path
from modules.tokenizer_utils import load_answer_vocab, load_phobert_tokenizer
from modules.visualization import visualize_ocr


MODEL_VARIANTS = ["A1", "A2", "B1", "B2 SFT", "B2 DPO"]


def _first_existing(paths: List[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists():
            return p
    return None


def _find_latest_checkpoint(run_hint: str) -> Optional[Path]:
    ckpt_dir = resolve_project_path("checkpoints")
    if not ckpt_dir.exists():
        return None
    candidates = sorted(ckpt_dir.glob(f"**/*{run_hint}*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0] if candidates else None


class DirectionAInferenceService:
    """Inference service wrapper for A1/A2 checkpoints."""

    def __init__(self, variant: str, checkpoint_path: Optional[str] = None) -> None:
        self.variant = variant.upper()
        model_cfg_path = "configs/model_a1.yaml" if self.variant == "A1" else "configs/model_a2.yaml"
        cfg = load_configs(
            [
                "configs/dataset.yaml",
                "configs/ocr.yaml",
                "configs/preprocessing.yaml",
                "configs/inference.yaml",
                "configs/training_a.yaml",
                model_cfg_path,
            ],
            required_fields=["model.text_encoder.model_name", "training.seed"],
            seed_key_candidates=["training.seed"],
        )
        self.cfg = resolve_config_paths(to_plain_dict(cfg))
        self.answer_vocab = load_answer_vocab(str(resolve_project_path("data/processed/answer_vocab.json")))
        self.tokenizer = load_phobert_tokenizer(self.cfg["model"]["text_encoder"]["model_name"])
        self.preprocessor = DirectionAPreprocessor(self.cfg, is_train=False)

        if self.variant == "A1":
            self.model = ModelA1(
                config=self.cfg,
                vocab_size=len(self.answer_vocab.token_to_id),
                answer_special_ids={
                    "pad_id": self.answer_vocab.pad_id,
                    "sos_id": self.answer_vocab.sos_id,
                    "eos_id": self.answer_vocab.eos_id,
                    "unk_id": self.answer_vocab.unk_id,
                },
            )
            ckpt_candidate = checkpoint_path or os.environ.get("A1_CHECKPOINT")
            default_candidates = [resolve_project_path("checkpoints/a1_best.pt")]
            latest = _find_latest_checkpoint("a1")
        else:
            self.model = ModelA2(
                config=self.cfg,
                vocab_size=len(self.answer_vocab.token_to_id),
                answer_special_ids={
                    "pad_id": self.answer_vocab.pad_id,
                    "sos_id": self.answer_vocab.sos_id,
                    "eos_id": self.answer_vocab.eos_id,
                    "unk_id": self.answer_vocab.unk_id,
                },
            )
            ckpt_candidate = checkpoint_path or os.environ.get("A2_CHECKPOINT")
            default_candidates = [resolve_project_path("checkpoints/a2_best.pt")]
            latest = _find_latest_checkpoint("a2")

        if latest is not None:
            default_candidates.append(latest)

        if ckpt_candidate:
            ckpt_path = resolve_project_path(ckpt_candidate)
        else:
            found = _first_existing(default_candidates)
            if found is None:
                raise FileNotFoundError(
                    f"Checkpoint not found for {self.variant}. Set env {self.variant}_CHECKPOINT or place checkpoint in checkpoints/."
                )
            ckpt_path = found

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt.get("model_state", ckpt), strict=False)
        self.model.eval()

    @torch.no_grad()
    def predict(self, image: Image.Image, question: str, ocr_tokens: List[Dict[str, Any]]) -> str:
        image_tensor = self.preprocessor(image).unsqueeze(0)

        q_enc = self.tokenizer(
            [question],
            truncation=True,
            max_length=int(self.cfg["model"]["text_encoder"]["max_question_len"]),
            padding=True,
            return_tensors="pt",
        )

        max_ocr_tokens = int(self.cfg["model"]["ocr"]["max_ocr_tokens"])
        ocr_text_ids = torch.zeros((1, max_ocr_tokens), dtype=torch.long)
        ocr_bboxes = torch.zeros((1, max_ocr_tokens, 4), dtype=torch.float32)
        ocr_mask = torch.zeros((1, max_ocr_tokens), dtype=torch.bool)
        ocr_vocab_ids = torch.full((1, max_ocr_tokens), self.answer_vocab.unk_id, dtype=torch.long)

        for idx, tok in enumerate(ocr_tokens[:max_ocr_tokens]):
            text = str(tok.get("text", "")).strip() or "<unk>"
            text_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            ocr_text_ids[0, idx] = int(text_ids[0] if text_ids else self.tokenizer.unk_token_id)
            bbox = tok.get("bbox", [0.0, 0.0, 0.0, 0.0])
            if len(bbox) == 4:
                ocr_bboxes[0, idx] = torch.tensor([float(v) for v in bbox], dtype=torch.float32)
            ocr_mask[0, idx] = True
            ocr_vocab_ids[0, idx] = self.answer_vocab.token_to_id.get(normalize_answer(text), self.answer_vocab.unk_id)

        batch = {
            "image": image_tensor,
            "question_input_ids": q_enc["input_ids"],
            "question_attention_mask": q_enc["attention_mask"],
            "ocr_text_ids": ocr_text_ids,
            "ocr_bboxes": ocr_bboxes,
            "ocr_attention_mask": ocr_mask,
            "ocr_token_vocab_ids": ocr_vocab_ids,
        }
        out = self.model(batch, target_ids=None)
        tokens = out["decoder"]["tokens"][0].tolist()
        return self.answer_vocab.decode_answer(tokens)


class DemoModelRegistry:
    """Lazy model registry for demo inference."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.cfg = cfg
        self.cache: Dict[str, Any] = {}

    def load(self, model_name: str) -> Any:
        if model_name in self.cache:
            return self.cache[model_name]

        if model_name == "B1":
            model = ModelBZeroShot(model_name=self.cfg["model_b1"]["model_name_or_path"])
        elif model_name == "B2 SFT":
            adapter = str(resolve_project_path(os.environ.get("B2_SFT_ADAPTER", "checkpoints/model_b2/final")))
            model = ModelBQLoRA(
                model_name=self.cfg["model_b2"]["model_name_or_path"],
                lora_cfg=self.cfg["model_b2"].get("lora", {}),
                quant_cfg=self.cfg["model_b2"].get("quantization", {}),
                gradient_checkpointing=False,
                device_map="auto",
                adapter_path=adapter,
                train_mode=False,
            )
        elif model_name == "B2 DPO":
            adapter = str(resolve_project_path(os.environ.get("B2_DPO_ADAPTER", "checkpoints/model_b2_dpo")))
            model = ModelBQLoRA(
                model_name=self.cfg["model_b2"]["model_name_or_path"],
                lora_cfg=self.cfg["model_b2"].get("lora", {}),
                quant_cfg=self.cfg["model_b2"].get("quantization", {}),
                gradient_checkpointing=False,
                device_map="auto",
                adapter_path=adapter,
                train_mode=False,
            )
        elif model_name in {"A1", "A2"}:
            model = DirectionAInferenceService(model_name)
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        self.cache[model_name] = model
        return model


def ensure_demo_dirs() -> None:
    resolve_project_path("demo").mkdir(parents=True, exist_ok=True)
    resolve_project_path("visualizations/ocr").mkdir(parents=True, exist_ok=True)


def format_image_id(image_path: str) -> str:
    return Path(image_path).stem


def run_single_model(
    registry: DemoModelRegistry,
    ocr_pipeline: Optional[OCRPipeline],
    image_path: str,
    question: str,
    model_name: str,
    temperature: float,
    max_answer_len: int,
    ocr_threshold: float,
) -> Dict[str, Any]:
    image = Image.open(image_path).convert("RGB")
    model = registry.load(model_name)

    if ocr_pipeline is not None:
        ocr_pipeline.confidence_threshold = float(ocr_threshold)
        ocr_tokens = ocr_pipeline.run_on_image(image_path)
    else:
        ocr_tokens = []

    ocr_texts = [str(t.get("text", "")) for t in ocr_tokens]
    ocr_vis_path = str(
        resolve_project_path(
            f"visualizations/ocr/{format_image_id(image_path)}_{model_name.replace(' ', '_')}.png"
        )
    )
    if ocr_tokens:
        visualize_ocr(image_path=image_path, ocr_tokens=ocr_tokens, output_path=ocr_vis_path)
    else:
        ocr_vis_path = ""

    start = time.perf_counter()
    attention_text = "Not available"

    if model_name == "B1":
        pred = model.predict(
            image=image,
            question=question,
            ocr_tokens=ocr_texts,
            max_new_tokens=max_answer_len,
            temperature=temperature,
            do_sample=False,
        ).prediction
    elif model_name in {"B2 SFT", "B2 DPO"}:
        out = model.generate(
            image=image,
            question=question,
            ocr_tokens=ocr_texts,
            max_new_tokens=max_answer_len,
            temperature=temperature,
            top_p=1.0,
            do_sample=False,
        )
        pred = out["prediction"]
    elif model_name in {"A1", "A2"}:
        pred = model.predict(image=image, question=question, ocr_tokens=ocr_tokens)
    else:
        pred = "Unsupported model selection."

    latency = time.perf_counter() - start

    return {
        "model": model_name,
        "prediction": pred,
        "latency_sec": latency,
        "ocr_tokens": ocr_tokens,
        "ocr_vis_path": ocr_vis_path,
        "attention_text": attention_text,
    }


def append_human_eval(log_row: Dict[str, Any], log_path: str = "demo/human_eval_log.jsonl") -> None:
    resolved = resolve_project_path(log_path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log_row, ensure_ascii=False) + "\n")


def build_app() -> gr.Blocks:
    ensure_demo_dirs()

    base_cfg = load_configs(
        [
            "configs/ocr.yaml",
            "configs/inference.yaml",
            "configs/training_a.yaml",
        ],
        required_fields=["ocr.confidence_threshold", "training.seed"],
        seed_key_candidates=["training.seed"],
    )
    cfg_dict = resolve_config_paths(to_plain_dict(base_cfg))

    b1_cfg = resolve_config_paths(
        to_plain_dict(
            load_configs(
                ["configs/model_b1.yaml", "configs/training_b.yaml"],
                required_fields=["model.model_name_or_path", "training.seed"],
                seed_key_candidates=["training.seed"],
            )
        )
    )
    b2_cfg = resolve_config_paths(
        to_plain_dict(
            load_configs(
                ["configs/model_b2.yaml", "configs/training_b.yaml"],
                required_fields=["model.model_name_or_path", "training.seed"],
                seed_key_candidates=["training.seed"],
            )
        )
    )

    merged_cfg = {
        "ocr": cfg_dict["ocr"],
        "inference": cfg_dict.get("inference", {}),
        "model_b1": b1_cfg["model"],
        "model_b2": b2_cfg["model"],
    }

    registry = DemoModelRegistry(merged_cfg)

    ocr_pipeline: Optional[OCRPipeline]
    try:
        ocr_pipeline = OCRPipeline(
            lang=cfg_dict["ocr"].get("lang", "vi"),
            confidence_threshold=float(cfg_dict["ocr"].get("confidence_threshold", 0.5)),
            max_ocr_tokens=int(cfg_dict["ocr"].get("max_ocr_tokens", 20)),
        )
    except Exception:
        ocr_pipeline = None

    with gr.Blocks(title="Vietnamese OCR-VQA Demo") as demo:
        gr.Markdown("# Vietnamese OCR-VQA Demo")
        state_last = gr.State({})

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="filepath", label="Input Image")
                question_input = gr.Textbox(label="Question", lines=2)
                model_selector = gr.Radio(choices=MODEL_VARIANTS, value="B1", label="Model")

                beam_slider = gr.Slider(minimum=1, maximum=5, value=3, step=1, label="Beam Size")
                temp_slider = gr.Slider(minimum=0.5, maximum=2.0, value=1.0, step=0.1, label="Temperature")
                max_len_slider = gr.Slider(minimum=10, maximum=50, value=20, step=1, label="Max Answer Length")
                ocr_thr_slider = gr.Slider(minimum=0.3, maximum=0.9, value=0.5, step=0.05, label="OCR Threshold")
                run_all_checkbox = gr.Checkbox(value=False, label="Run all models on this input")

                run_btn = gr.Button("Run Inference")

            with gr.Column(scale=1):
                pred_output = gr.Textbox(label="Predicted Answer")
                latency_output = gr.Textbox(label="Inference Time (seconds)")
                ocr_image_output = gr.Image(type="filepath", label="OCR Visualization")
                attention_output = gr.Textbox(label="Attention Heatmap")
                table_output = gr.Dataframe(
                    headers=["Model", "Prediction", "Latency (s)"],
                    label="Side-by-side Results",
                    visible=True,
                )

        gr.Markdown("## Human Evaluation")
        with gr.Row():
            star_rating = gr.Slider(minimum=1, maximum=5, value=5, step=1, label="Star Rating")
            comment_input = gr.Textbox(label="Comment", lines=2)
            submit_btn = gr.Button("Submit Evaluation")
        submit_status = gr.Textbox(label="Submission Status")

        def _run_inference(
            image_path: str,
            question: str,
            model_name: str,
            beam_size: int,
            temperature: float,
            max_answer_len: int,
            ocr_threshold: float,
            run_all: bool,
        ) -> Tuple[str, str, str, str, List[List[Any]], Dict[str, Any]]:
            if not image_path:
                return "Please upload an image.", "0.0", "", "Not available", [], {}
            if not question.strip():
                return "Please enter a question.", "0.0", "", "Not available", [], {}

            if run_all:
                rows = []
                last_result: Dict[str, Any] = {}
                for name in MODEL_VARIANTS:
                    try:
                        result = run_single_model(
                            registry=registry,
                            ocr_pipeline=ocr_pipeline,
                            image_path=image_path,
                            question=question,
                            model_name=name,
                            temperature=temperature,
                            max_answer_len=max_answer_len,
                            ocr_threshold=ocr_threshold,
                        )
                    except Exception as exc:
                        result = {
                            "model": name,
                            "prediction": f"Error: {repr(exc)}",
                            "latency_sec": 0.0,
                            "ocr_vis_path": "",
                            "attention_text": "Not available",
                        }
                    rows.append([name, result["prediction"], round(float(result["latency_sec"]), 4)])
                    last_result = result

                return (
                    "Completed all model runs.",
                    "See table",
                    last_result.get("ocr_vis_path", ""),
                    "Not available for side-by-side output.",
                    rows,
                    {
                        "timestamp": datetime.utcnow().isoformat(),
                        "model": "ALL",
                        "image_id": Path(image_path).name,
                        "question": question,
                        "prediction": "see_table",
                    },
                )

            try:
                result = run_single_model(
                    registry=registry,
                    ocr_pipeline=ocr_pipeline,
                    image_path=image_path,
                    question=question,
                    model_name=model_name,
                    temperature=temperature,
                    max_answer_len=max_answer_len,
                    ocr_threshold=ocr_threshold,
                )
                pred = result["prediction"]
                latency = f"{float(result['latency_sec']):.4f}"
                ocr_vis = result.get("ocr_vis_path", "")
                attn_text = result.get("attention_text", "Not available")
            except Exception as exc:
                pred = f"Inference error: {repr(exc)}"
                latency = "0.0000"
                ocr_vis = ""
                attn_text = "Not available"

            return (
                pred,
                latency,
                ocr_vis,
                attn_text,
                [[model_name, pred, latency]],
                {
                    "timestamp": datetime.utcnow().isoformat(),
                    "model": model_name,
                    "image_id": Path(image_path).name,
                    "question": question,
                    "prediction": pred,
                },
            )

        def _submit_eval(stars: int, comment: str, state_payload: Dict[str, Any]) -> str:
            if not state_payload:
                return "No inference result available to annotate."
            row = {
                "timestamp": datetime.utcnow().isoformat(),
                "model": state_payload.get("model", "unknown"),
                "image_id": state_payload.get("image_id", "unknown"),
                "question": state_payload.get("question", ""),
                "prediction": state_payload.get("prediction", ""),
                "star_rating": int(stars),
                "comment": comment.strip(),
            }
            append_human_eval(row)
            return "Evaluation submitted and saved to demo/human_eval_log.jsonl"

        run_btn.click(
            fn=_run_inference,
            inputs=[
                image_input,
                question_input,
                model_selector,
                beam_slider,
                temp_slider,
                max_len_slider,
                ocr_thr_slider,
                run_all_checkbox,
            ],
            outputs=[pred_output, latency_output, ocr_image_output, attention_output, table_output, state_last],
        )

        submit_btn.click(
            fn=_submit_eval,
            inputs=[star_rating, comment_input, state_last],
            outputs=[submit_status],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860)
