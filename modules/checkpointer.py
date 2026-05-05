"""Checkpoint save and restore utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


class Checkpointer:
    """Generic checkpoint manager for training loops."""

    def __init__(self, checkpoint_dir: str = "checkpoints") -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        run_name: str,
        epoch: int,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Save model and training state to disk."""
        ckpt_path = self.checkpoint_dir / f"{run_name}_epoch_{epoch:03d}.pt"
        payload: Dict[str, Any] = {
            "epoch": epoch,
            "model_state": model.state_dict(),
        }
        if optimizer is not None:
            payload["optimizer_state"] = optimizer.state_dict()
        if scheduler is not None:
            payload["scheduler_state"] = scheduler.state_dict()
        if extra_state is not None:
            payload["extra_state"] = extra_state

        torch.save(payload, ckpt_path)
        return str(ckpt_path)

    def load(
        self,
        checkpoint_path: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        map_location: str | torch.device = "cpu",
    ) -> Dict[str, Any]:
        """Load checkpoint and restore model/optimizer/scheduler states."""
        ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        model_state = ckpt["model_state"] if "model_state" in ckpt else ckpt
        model.load_state_dict(model_state, strict=False)

        if optimizer is not None and "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if scheduler is not None and "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])

        return {
            "epoch": int(ckpt.get("epoch", 0)),
            "extra_state": ckpt.get("extra_state", {}),
        }


if __name__ == "__main__":
    model = torch.nn.Linear(8, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    checkpointer = Checkpointer("checkpoints")

    path = checkpointer.save("checkpointer_smoke", epoch=1, model=model, optimizer=optimizer, extra_state={"x": 1})
    restored = checkpointer.load(path, model, optimizer=optimizer)
    print("Restored checkpoint meta:", restored)
