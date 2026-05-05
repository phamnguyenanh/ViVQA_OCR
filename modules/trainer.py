"""Accelerate-based trainer abstractions for OCR-VQA experiments."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import torch
from accelerate import Accelerator
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from modules.checkpointer import Checkpointer


class FreezeScheduler:
    """Freeze/unfreeze scheduler for Direction A backbones."""

    def __init__(self, warmup_epochs: int, logger: Any) -> None:
        self.warmup_epochs = warmup_epochs
        self.logger = logger
        self._is_frozen: Optional[bool] = None

    @staticmethod
    def freeze_backbone(model: torch.nn.Module) -> None:
        base_model = model.module if hasattr(model, "module") else model
        for param in base_model.visual_encoder.parameters():
            param.requires_grad = False
        for param in base_model.text_encoder.parameters():
            param.requires_grad = False

    @staticmethod
    def unfreeze_backbone(model: torch.nn.Module) -> None:
        base_model = model.module if hasattr(model, "module") else model
        for param in base_model.visual_encoder.parameters():
            param.requires_grad = True
        for param in base_model.text_encoder.parameters():
            param.requires_grad = True

    def apply(self, epoch: int, model: torch.nn.Module) -> None:
        should_freeze = epoch <= self.warmup_epochs
        if self._is_frozen is not None and should_freeze == self._is_frozen:
            return

        if should_freeze:
            self.freeze_backbone(model)
            self.logger.info("FreezeScheduler | epoch=%d | action=freeze_backbones", epoch)
        else:
            self.unfreeze_backbone(model)
            self.logger.info("FreezeScheduler | epoch=%d | action=unfreeze_backbones", epoch)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        self.logger.info(
            "FreezeScheduler state | epoch=%d | trainable_params=%d | frozen_params=%d",
            epoch,
            trainable,
            frozen,
        )
        self._is_frozen = should_freeze


@dataclass
class EarlyStoppingState:
    best_value: Optional[float]
    best_checkpoint_path: Optional[str]
    counter: int
    should_stop: bool


class EarlyStopping:
    """Early stopping utility with optional best-weight restoration."""

    def __init__(
        self,
        monitor: str,
        mode: str,
        patience: int,
        min_delta: float,
        restore_best_weights: bool,
        logger: Any,
    ) -> None:
        if mode not in {"max", "min"}:
            raise ValueError(f"mode must be 'max' or 'min', got {mode}")

        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.logger = logger

        self.best_value: Optional[float] = None
        self.best_checkpoint_path: Optional[str] = None
        self.best_state_dict: Optional[Dict[str, torch.Tensor]] = None
        self.counter = 0
        self.should_stop = False

    def _is_improvement(self, current: float) -> bool:
        if self.best_value is None:
            return True
        if self.mode == "max":
            return current > (self.best_value + self.min_delta)
        return current < (self.best_value - self.min_delta)

    def step(self, current_metric: float, model: torch.nn.Module, checkpoint_path: Optional[str]) -> None:
        improved = self._is_improvement(current_metric)
        if improved:
            self.best_value = current_metric
            self.best_checkpoint_path = checkpoint_path
            self.counter = 0
            if self.restore_best_weights:
                self.best_state_dict = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        self.logger.info(
            "EarlyStopping | monitor=%s | current=%.6f | best=%s | counter=%d/%d | stop=%s",
            self.monitor,
            current_metric,
            "None" if self.best_value is None else f"{self.best_value:.6f}",
            self.counter,
            self.patience,
            self.should_stop,
        )

    def restore(self, model: torch.nn.Module) -> None:
        if not self.restore_best_weights:
            return
        if self.best_state_dict is None:
            self.logger.warning("EarlyStopping restore requested but no best state is available")
            return
        model.load_state_dict(self.best_state_dict)
        self.logger.info("EarlyStopping restored best in-memory weights")

    def state_dict(self) -> Dict[str, Any]:
        return {
            "monitor": self.monitor,
            "mode": self.mode,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "restore_best_weights": self.restore_best_weights,
            "best_value": self.best_value,
            "best_checkpoint_path": self.best_checkpoint_path,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.best_value = state.get("best_value")
        self.best_checkpoint_path = state.get("best_checkpoint_path")
        self.counter = int(state.get("counter", 0))
        self.should_stop = bool(state.get("should_stop", False))


class ScheduledSamplingController:
    """Teacher-forcing ratio scheduler for Direction A."""

    def __init__(
        self,
        enabled: bool,
        warmup_epochs: int,
        initial_ratio: float,
        final_ratio: float,
        decay_over_epochs: int,
    ) -> None:
        self.enabled = enabled
        self.warmup_epochs = warmup_epochs
        self.initial_ratio = initial_ratio
        self.final_ratio = final_ratio
        self.decay_over_epochs = max(1, decay_over_epochs)

    def ratio_for_epoch(self, epoch: int) -> float:
        if not self.enabled or epoch <= self.warmup_epochs:
            return self.initial_ratio

        progress = min(max(epoch - self.warmup_epochs, 0), self.decay_over_epochs)
        delta = self.initial_ratio - self.final_ratio
        ratio = self.initial_ratio - (delta * (progress / self.decay_over_epochs))
        return max(self.final_ratio, ratio)


class SessionTimer:
    """Track session elapsed and estimated remaining time."""

    def __init__(self, max_hours: float = 12.0, force_stop_after_hours: float = 11.0) -> None:
        self.start = time.time()
        self.max_hours = max_hours
        self.force_stop_after_hours = force_stop_after_hours

    def elapsed_hours(self) -> float:
        return (time.time() - self.start) / 3600.0

    def remaining_hours(self) -> float:
        return max(0.0, self.max_hours - self.elapsed_hours())

    def should_force_stop(self) -> bool:
        return self.elapsed_hours() > self.force_stop_after_hours


def build_direction_a_optimizer(model: torch.nn.Module, training_cfg: Dict[str, Any]) -> AdamW:
    """Build AdamW optimizer with differential learning rates for Direction A."""
    lr_cfg = training_cfg["learning_rates"]
    wd = float(training_cfg["weight_decay"])

    visual_params = list(model.visual_encoder.parameters())
    text_params = list(model.text_encoder.parameters())

    excluded_ids = {id(p) for p in visual_params + text_params}
    other_params = [p for p in model.parameters() if id(p) not in excluded_ids]

    optimizer = AdamW(
        [
            {"params": visual_params, "lr": float(lr_cfg["visual_encoder"]), "weight_decay": wd},
            {"params": text_params, "lr": float(lr_cfg["text_encoder"]), "weight_decay": wd},
            {"params": other_params, "lr": float(lr_cfg["decoder_fusion"]), "weight_decay": wd},
        ]
    )
    return optimizer


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    num_training_steps: int,
    warmup_ratio: float,
) -> Any:
    """Build cosine LR scheduler from HuggingFace transformers."""
    warmup_steps = int(num_training_steps * warmup_ratio)
    return get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps,
    )


class DirectionATrainer:
    """Accelerate trainer for Direction A custom architectures."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        accelerator: Accelerator,
        checkpointer: Checkpointer,
        logger: Any,
        training_cfg: Dict[str, Any],
        early_stopper: Optional[EarlyStopping] = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.accelerator = accelerator
        self.checkpointer = checkpointer
        self.logger = logger
        self.training_cfg = training_cfg
        self.early_stopper = early_stopper

        self.freeze_scheduler = FreezeScheduler(
            warmup_epochs=int(training_cfg["warmup_epochs"]),
            logger=logger,
        )
        ss_cfg = training_cfg.get("scheduled_sampling", {})
        self.sampling_controller = ScheduledSamplingController(
            enabled=bool(ss_cfg.get("enabled", False)),
            warmup_epochs=int(training_cfg["warmup_epochs"]),
            initial_ratio=float(ss_cfg.get("initial_ratio", 1.0)),
            final_ratio=float(ss_cfg.get("final_ratio", 0.5)),
            decay_over_epochs=int(ss_cfg.get("decay_over_epochs", 10)),
        )
        self.max_grad_norm = float(training_cfg.get("max_grad_norm", 1.0))
        self.label_smoothing = float(training_cfg.get("label_smoothing", 0.0))
        self.session_timer = SessionTimer()

    def _compute_loss(self, probs: torch.Tensor, target_ids: torch.Tensor, pad_token_id: int) -> torch.Tensor:
        """Compute token-level NLL loss from probabilities.

        Args:
            probs: Probability tensor [B, T-1, V].
            target_ids: Token ids [B, T].
            pad_token_id: Padding id.
        """
        targets = target_ids[:, 1:]
        valid_mask = targets.ne(pad_token_id)

        probs = probs.clamp_min(1e-8)
        target_probs = probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        nll = -torch.log(target_probs)

        if self.label_smoothing > 0:
            smooth = -torch.log(probs).mean(dim=-1)
            nll = (1.0 - self.label_smoothing) * nll + self.label_smoothing * smooth

        nll = nll * valid_mask.float()
        denom = valid_mask.float().sum().clamp_min(1.0)
        return nll.sum() / denom

    def train(
        self,
        run_name: str,
        train_loader: DataLoader,
        dev_loader: DataLoader,
        answer_vocab_ids: Dict[str, int],
        evaluate_fn: Callable[[torch.nn.Module, DataLoader], Dict[str, float]],
        start_epoch: int = 1,
        num_epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Train Direction A model with evaluation, checkpointing, and early stopping."""
        total_epochs = num_epochs or int(self.training_cfg["num_epochs"])
        eval_interval = int(self.training_cfg.get("eval_every_n_epochs", 1))
        save_interval = int(self.training_cfg.get("save_every_n_epochs", 1))

        history: Dict[str, list] = {"train_loss": [], "val_anls": []}
        global_step = 0

        for epoch in range(start_epoch, total_epochs + 1):
            self.model.train()
            self.freeze_scheduler.apply(epoch, self.model)

            teacher_forcing_ratio = self.sampling_controller.ratio_for_epoch(epoch)
            epoch_loss = 0.0
            update_steps = 0

            for step, batch in enumerate(train_loader, start=1):
                with self.accelerator.accumulate(self.model):
                    target_ids = batch["answer_token_ids"]
                    outputs = self.model(batch, target_ids=target_ids, teacher_forcing_ratio=teacher_forcing_ratio)
                    probs = outputs["decoder"]["probs"]
                    loss = self._compute_loss(probs, target_ids, pad_token_id=int(answer_vocab_ids["pad_id"]))

                    self.accelerator.backward(loss)

                    if self.accelerator.sync_gradients and self.max_grad_norm > 0:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)

                if self.accelerator.sync_gradients:
                    global_step += 1
                    update_steps += 1
                    epoch_loss += float(loss.detach().item())

                    if global_step % 50 == 0:
                        lr_values = [pg["lr"] for pg in self.optimizer.param_groups]
                        self.logger.info(
                            "Epoch=%d UpdateStep=%d Loss=%.6f TeacherForcing=%.4f LR=%s",
                            epoch,
                            global_step,
                            float(loss.detach().item()),
                            teacher_forcing_ratio,
                            ",".join([f"{lr:.2e}" for lr in lr_values]),
                        )

            avg_train_loss = epoch_loss / max(update_steps, 1)
            history["train_loss"].append(avg_train_loss)
            self.logger.info(
                "Epoch=%d completed | avg_train_loss=%.6f | teacher_forcing_ratio=%.4f",
                epoch,
                avg_train_loss,
                teacher_forcing_ratio,
            )

            checkpoint_path: Optional[str] = None
            if epoch % save_interval == 0 and self.accelerator.is_main_process:
                checkpoint_path = self.checkpointer.save(
                    run_name=run_name,
                    epoch=epoch,
                    model=self.accelerator.unwrap_model(self.model),
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    extra_state={
                        "teacher_forcing_ratio": teacher_forcing_ratio,
                        "early_stopping": self.early_stopper.state_dict() if self.early_stopper else {},
                    },
                )
                self.logger.info("Checkpoint saved: %s", checkpoint_path)

            if epoch % eval_interval == 0:
                self.model.eval()
                metrics = evaluate_fn(self.model, dev_loader)
                monitored = float(metrics.get("anls", 0.0))
                history["val_anls"].append(monitored)
                self.logger.info("Validation metrics at epoch=%d: %s", epoch, metrics)

                stop_now = False
                if self.early_stopper is not None and self.accelerator.is_main_process:
                    self.early_stopper.step(monitored, self.accelerator.unwrap_model(self.model), checkpoint_path)
                    if self.early_stopper.should_stop:
                        self.logger.info("Early stopping triggered. Restoring best weights.")
                        self.early_stopper.restore(self.accelerator.unwrap_model(self.model))
                        stop_now = True

                if self.accelerator.num_processes > 1:
                    stop_tensor = torch.tensor([1 if stop_now else 0], device=self.accelerator.device)
                    stop_all = self.accelerator.gather(stop_tensor).max().item() > 0
                else:
                    stop_all = stop_now

                if stop_all:
                    break

            elapsed = self.session_timer.elapsed_hours()
            remaining = self.session_timer.remaining_hours()
            self.logger.info(
                "Session timing | epoch=%d | elapsed_hours=%.2f | remaining_hours=%.2f",
                epoch,
                elapsed,
                remaining,
            )
            if self.session_timer.should_force_stop() and self.accelerator.is_main_process:
                ckpt = self.checkpointer.save(
                    run_name=run_name,
                    epoch=epoch,
                    model=self.accelerator.unwrap_model(self.model),
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    extra_state={"reason": "session_time_limit"},
                )
                self.logger.info(
                    "Session time limit reached. Checkpoint saved. Resume with resume_from_checkpoint: %s",
                    ckpt,
                )
                break

        return history


if __name__ == "__main__":
    print("Trainer smoke test: classes loaded successfully.")
