# Vietnamese OCR-VQA (Kaggle-Ready)

This repository contains an end-to-end OCR-VQA research pipeline for Vietnamese text-rich images, optimized to run reliably on Kaggle free GPU (T4 x1/x2, 12-hour sessions).

## What is implemented
- Direction A (custom models):
  - A1: ConvNeXt-Tiny + PhoBERT + MCAN + LSTM decoder + OCR copy
  - A2: ConvNeXt-Tiny + PhoBERT + MCAN + Transformer decoder + OCR copy
- Direction B (foundation models):
  - B1: Qwen2-VL-2B zero-shot
  - B2: Qwen2-VL-2B QLoRA fine-tuning
  - B2+DPO: DPO on top of B2 adapter
- Offline OCR cache with PaddleOCR + VietOCR
- Unified evaluation with EM, VQA soft accuracy, ANLS, ROUGE-L, BLEU-1/4, BERTScore, OCR grounding
- Gradio demo with lazy model loading and human evaluation logging

## Dataset format support
The loader supports both:
- flat list records
- COCO-style `{images, annotations}`

Current dataset is COCO-style and is normalized by `modules/dataset_format.py`.

## Kaggle installation cell (paste exactly)
```python
!pip install -q -r requirements.txt
# Use PaddlePaddle CPU to avoid NCCL conflict with PyTorch GPU
!pip install -q paddlepaddle==3.3.0
!pip install -q langchain-text-splitters
!pip install -q paddleocr
!pip install -q vietocr==0.3.13
!python -c "import paddle; print('PaddlePaddle:', paddle.__version__)"
!python -c "from paddleocr import PaddleOCR; print('PaddleOCR: OK')"
!python -c "from vietocr.tool.predictor import Predictor; print('VietOCR: OK')"
!python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

## Required environment variables (Kaggle)
In notebook cells before running scripts:
```python
import os
os.environ['KAGGLE_ENV'] = '1'
os.environ['OCRVQA_PROJECT_ROOT'] = '/kaggle/working/ViVQA_OCR'
# Optional explicit dataset root:
# os.environ['OCRVQA_DATASET_ROOT'] = '/kaggle/input/<your-dataset>/dataset'
```

## Quick debug mode (recommended first)
Use sample limits to validate the whole pipeline fast:
```python
os.environ['OCVVQA__dataset__train_sample_limit'] = '128'
os.environ['OCVVQA__dataset__val_sample_limit'] = '64'
os.environ['OCVVQA__dataset__test_sample_limit'] = '64'
```

Unset them for full training:
```python
for k in ['OCVVQA__dataset__train_sample_limit','OCVVQA__dataset__val_sample_limit','OCVVQA__dataset__test_sample_limit']:
    os.environ.pop(k, None)
```

## Runbook: Kaggle Account A (Direction A)
1. Open `notebooks/notebook_2_train_direction_a.ipynb`.
2. Run install cell.
3. Set env vars and optional debug limits.
4. Run:
   - `scripts/check_dataset.py`
   - `scripts/precompute_ocr.py`
   - `train_direction_a.py` for A1
   - `train_direction_a.py` for A2
5. Optional comparison: run `notebooks/notebook_3_compare_direction_a.ipynb`.
6. Package checkpoints:
```bash
tar -czf /kaggle/working/checkpoints_direction_a.tar.gz -C /kaggle/working ViVQA_OCR/checkpoints
```
7. Download the tar from Kaggle Output.

## Runbook: Kaggle Account B (Direction B)
1. Open `notebooks/notebook_4_train_direction_b.ipynb`.
2. Run install cell.
3. Set env vars and optional debug limits.
4. Run B2 training:
```bash
python train_direction_b.py --run_name b2_kaggle --zero_shot_samples 100 --config_paths configs/dataset.yaml configs/ocr.yaml configs/training_b.yaml configs/model_b2.yaml
```
5. Build DPO pairs from trained adapter:
```bash
python scripts/dpo_data_builder.py --adapter_path checkpoints/b2_kaggle/final --split dev --max_samples 2000 --output_path data/dpo_pairs.jsonl --config_paths configs/dataset.yaml configs/ocr.yaml configs/model_b2.yaml configs/training_b.yaml
```
6. Run DPO:
```bash
python train_dpo.py --sft_adapter_path checkpoints/b2_kaggle/final --dpo_pairs_path data/dpo_pairs.jsonl --output_dir checkpoints/model_b2_dpo --config_paths configs/model_b2.yaml configs/training_b.yaml
```
7. Evaluate with `notebooks/notebook_5_compare_direction_b.ipynb`.
8. Package checkpoints:
```bash
tar -czf /kaggle/working/checkpoints_direction_b.tar.gz -C /kaggle/working ViVQA_OCR/checkpoints
```

## Global comparison
Run `notebooks/notebook_6_global_comparison.ipynb` after all model outputs exist.

## Local run (after downloading checkpoints)
1. Install dependencies (`requirements.txt` and OCR stack order).
2. Place extracted checkpoints under project `checkpoints/`.
3. Set adapter/checkpoint env vars if using custom paths:
```bash
set A1_CHECKPOINT=checkpoints\a1_kaggle\a1_kaggle_epoch_010.pt
set A2_CHECKPOINT=checkpoints\a2_kaggle\a2_kaggle_epoch_010.pt
set B2_SFT_ADAPTER=checkpoints\b2_kaggle\final
set B2_DPO_ADAPTER=checkpoints\model_b2_dpo
```
4. Launch demo:
```bash
python gradio_app.py
```

## Notes on performance and stability
- BERTScore is forced to CPU by default to avoid GPU memory conflicts.
- Direction B defaults are tuned for T4 memory (`batch_size=1`, grad accumulation).
- Direction A uses gradient accumulation and frozen-backbone warmup.
- All entry points set global seeds from config.
- Paths are resolved through `modules/runtime_utils.py` for local/Kaggle portability.

## Key scripts
- OCR cache: `scripts/precompute_ocr.py`
- Train A: `train_direction_a.py`
- Train B: `train_direction_b.py`
- Build DPO data: `scripts/dpo_data_builder.py`
- Train DPO: `train_dpo.py`
- Evaluate: `evaluate.py`
- Demo: `gradio_app.py`
