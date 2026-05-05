"""Runtime and path utilities for local and Kaggle execution."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


KAGGLE_WORKING = Path("/kaggle/working")
KAGGLE_INPUT = Path("/kaggle/input")


def is_kaggle_environment() -> bool:
    """Return True when running inside Kaggle kernels."""
    return bool(os.environ.get("KAGGLE_ENV")) or KAGGLE_WORKING.exists()


def get_project_root() -> Path:
    """Resolve project root from environment or runtime context.

    Priority:
    1. OCRVQA_PROJECT_ROOT environment variable.
    2. Current working directory.
    """
    env_root = os.environ.get("OCRVQA_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path.cwd().resolve()


def _looks_like_dataset_root(path: Path) -> bool:
    return (
        (path / "train.json").exists()
        and (path / "dev.json").exists()
        and (path / "test.json").exists()
        and (path / "images").exists()
    )


def discover_kaggle_dataset_root() -> Optional[Path]:
    """Find dataset root under /kaggle/input with expected split files."""
    if not KAGGLE_INPUT.exists():
        return None

    for candidate in KAGGLE_INPUT.glob("*"):
        if not candidate.is_dir():
            continue
        if _looks_like_dataset_root(candidate):
            return candidate
        dataset_sub = candidate / "dataset"
        if _looks_like_dataset_root(dataset_sub):
            return dataset_sub
    return None


def resolve_dataset_root(configured_root: str) -> Path:
    """Resolve dataset root path for local or Kaggle runs."""
    env_override = os.environ.get("OCRVQA_DATASET_ROOT")
    if env_override:
        override = Path(env_override).expanduser().resolve()
        if _looks_like_dataset_root(override):
            return override

    project_root = get_project_root()
    configured = Path(configured_root)
    if configured.is_absolute() and configured.exists():
        return configured

    local_candidate = (project_root / configured).resolve()
    if _looks_like_dataset_root(local_candidate):
        return local_candidate

    if is_kaggle_environment():
        kaggle_candidate = discover_kaggle_dataset_root()
        if kaggle_candidate is not None:
            return kaggle_candidate.resolve()

    return local_candidate


def resolve_project_path(path_value: str, project_root: Optional[Path] = None) -> Path:
    """Resolve a potentially relative path against project root."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    base = project_root or get_project_root()
    return (base / path).resolve()


def _resolve_dataset_relative_path(path_value: str, dataset_root: Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path

    parts = path.parts
    if len(parts) >= 1 and parts[0] == "dataset":
        return (dataset_root / Path(*parts[1:])).resolve()
    return (dataset_root / path).resolve()


def resolve_config_paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve all important file-system paths in merged config.

    This function keeps the same config schema but converts path fields to
    absolute paths suitable for both local and Kaggle execution.
    """
    out = deepcopy(cfg)
    project_root = get_project_root()

    dataset_cfg = out.get("dataset", {})
    dataset_root = resolve_dataset_root(str(dataset_cfg.get("root_dir", "dataset")))

    if "dataset" in out:
        out["dataset"]["root_dir"] = str(dataset_root)
        out["dataset"]["images_dir"] = str(_resolve_dataset_relative_path(str(dataset_cfg.get("images_dir", "images")), dataset_root))
        out["dataset"]["train_json"] = str(_resolve_dataset_relative_path(str(dataset_cfg.get("train_json", "train.json")), dataset_root))
        out["dataset"]["dev_json"] = str(_resolve_dataset_relative_path(str(dataset_cfg.get("dev_json", "dev.json")), dataset_root))
        out["dataset"]["test_json"] = str(_resolve_dataset_relative_path(str(dataset_cfg.get("test_json", "test.json")), dataset_root))

        for key in ["ocr_cache_dir", "processed_dir"]:
            if key in dataset_cfg:
                out["dataset"][key] = str(resolve_project_path(str(dataset_cfg[key]), project_root))

    if "ocr" in out:
        for key in ["cache_file_train", "cache_file_dev", "cache_file_test"]:
            if key in out["ocr"]:
                out["ocr"][key] = str(resolve_project_path(str(out["ocr"][key]), project_root))

    if "visualization" in out and "output_dir" in out["visualization"]:
        out["visualization"]["output_dir"] = str(resolve_project_path(str(out["visualization"]["output_dir"]), project_root))

    return out


def ensure_dir(path_value: str | Path) -> Path:
    """Create directory if needed and return resolved Path."""
    p = Path(path_value)
    p.mkdir(parents=True, exist_ok=True)
    return p.resolve()


if __name__ == "__main__":
    resolved = resolve_config_paths(
        {
            "dataset": {
                "root_dir": "dataset",
                "images_dir": "dataset/images",
                "train_json": "dataset/train.json",
                "dev_json": "dataset/dev.json",
                "test_json": "dataset/test.json",
                "ocr_cache_dir": "data/ocr_cache",
                "processed_dir": "data/processed",
            },
            "ocr": {
                "cache_file_train": "data/ocr_cache/train_ocr.jsonl",
                "cache_file_dev": "data/ocr_cache/dev_ocr.jsonl",
                "cache_file_test": "data/ocr_cache/test_ocr.jsonl",
            },
        }
    )
    print("Kaggle:", is_kaggle_environment())
    print("Project root:", get_project_root())
    print("Resolved dataset root:", resolved["dataset"]["root_dir"])
