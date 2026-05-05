"""Configuration loading utilities with validation and reproducibility controls."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
import yaml

from modules.runtime_utils import get_project_root, is_kaggle_environment


def set_global_seed(seed: int) -> None:
    """Set random seed across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _deep_get(cfg: Mapping[str, Any], key_path: str) -> Any:
    node: Any = cfg
    for key in key_path.split("."):
        if not isinstance(node, Mapping) or key not in node:
            raise ValueError(f"Missing required config field: {key_path}")
        node = node[key]
    return node


def _apply_env_overrides(cfg: DictConfig, prefix: str = "OCVVQA__") -> DictConfig:
    """Apply environment variable overrides.

    Example:
        OCVVQA__training__batch_size=8 -> cfg.training.batch_size = 8
    """
    updates: Dict[str, Any] = {}
    for env_key, env_value in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        path = env_key[len(prefix) :].replace("__", ".").lower()
        parsed = yaml.safe_load(env_value)
        updates[path] = parsed

    if not updates:
        return cfg

    merged = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(merged, dict)
    for key_path, value in updates.items():
        keys = key_path.split(".")
        node = merged
        for key in keys[:-1]:
            if key not in node or not isinstance(node[key], dict):
                node[key] = {}
            node = node[key]
        node[keys[-1]] = value
    return OmegaConf.create(merged)


def load_configs(
    config_paths: List[str],
    required_fields: Optional[List[str]] = None,
    seed_key_candidates: Optional[List[str]] = None,
) -> DictConfig:
    """Load and merge YAML configs, apply env overrides, validate, and set seed."""
    if not config_paths:
        raise ValueError("config_paths must contain at least one YAML file path")

    cfg = OmegaConf.create()
    for path in config_paths:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        cfg = OmegaConf.merge(cfg, OmegaConf.load(p))

    cfg = _apply_env_overrides(cfg)
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(cfg_dict, dict)

    for field in required_fields or []:
        _deep_get(cfg_dict, field)

    seed_candidates = seed_key_candidates or ["training.seed", "seed"]
    for key_path in seed_candidates:
        try:
            seed_value = int(_deep_get(cfg_dict, key_path))
            set_global_seed(seed_value)
            break
        except Exception:
            continue

    return cfg


def to_plain_dict(cfg: DictConfig) -> Dict[str, Any]:
    """Convert OmegaConf DictConfig to plain dictionary."""
    container = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(container, dict):
        raise ValueError("Expected top-level config container to be a dictionary")
    return container


def render_config(cfg: DictConfig) -> str:
    """Render merged configuration as YAML string."""
    return OmegaConf.to_yaml(cfg)


if __name__ == "__main__":
    try:
        cfg = load_configs(["configs/training_a.yaml"], required_fields=["training.seed"])
        print("Loaded config:\n", render_config(cfg))
        print("Kaggle environment detected:", is_kaggle_environment())
        print("Project root:", get_project_root())
        print("Seed from config:", cfg.training.seed)
    except Exception as exc:  # pragma: no cover
        print("Config loader smoke test warning:", exc)
