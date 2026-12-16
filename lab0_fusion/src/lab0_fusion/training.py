"""Deterministic training and evaluation utilities."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Literal, TypeAlias, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from lab0_fusion.config import TrainingConfig

Batch: TypeAlias = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
Loader: TypeAlias = DataLoader[Batch]
Corruption = Literal["clean", "zero_image", "zero_audio", "shuffle_audio"]


@dataclass(frozen=True)
class TrainingResult:
    """Best state and epoch-level learning curves."""

    history: list[dict[str, float]]
    best_epoch: int
    best_val_loss: float


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch and request deterministic kernels."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def select_device(requested: str) -> torch.device:
    """Resolve an explicit device or choose the fastest available backend."""

    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available")
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _apply_corruption(
    image: torch.Tensor, audio: torch.Tensor, corruption: Corruption
) -> tuple[torch.Tensor, torch.Tensor]:
    if corruption == "zero_image":
        image = torch.zeros_like(image)
    elif corruption == "zero_audio":
        audio = torch.zeros_like(audio)
    elif corruption == "shuffle_audio":
        audio = torch.roll(audio, shifts=1, dims=0)
    return image, audio


def _classification_metrics(
    labels: list[int], predictions: list[int], num_classes: int = 10
) -> dict[str, object]:
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for label, prediction in zip(labels, predictions, strict=True):
        confusion[label, prediction] += 1
    total = int(confusion.sum())
    accuracy = float(np.trace(confusion) / total) if total else 0.0
    recalls: list[float] = []
    f1_scores: list[float] = []
    for class_index in range(num_classes):
        true_positive = int(confusion[class_index, class_index])
        false_negative = int(confusion[class_index, :].sum()) - true_positive
        false_positive = int(confusion[:, class_index].sum()) - true_positive
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        f1_scores.append(f1)
    return {
        "accuracy": accuracy,
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1_scores)),
        "confusion_matrix": confusion.tolist(),
    }


def evaluate(
    model: nn.Module,
    loader: Loader,
    device: torch.device,
    corruption: Corruption = "clean",
    include_predictions: bool = False,
) -> dict[str, object]:
    """Evaluate one model under a controlled modality corruption."""

    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    labels: list[int] = []
    predictions: list[int] = []
    loss_sum = 0.0
    with torch.inference_mode():
        for image, audio, label in loader:
            image = image.to(device)
            audio = audio.to(device)
            label = label.to(device)
            image, audio = _apply_corruption(image, audio, corruption)
            logits = model(image, audio)
            loss_sum += float(criterion(logits, label).item())
            labels.extend(cast(list[int], label.cpu().tolist()))
            predictions.extend(cast(list[int], logits.argmax(dim=1).cpu().tolist()))
    metrics = _classification_metrics(labels, predictions)
    metrics["loss"] = loss_sum / max(len(labels), 1)
    metrics["samples"] = len(labels)
    if include_predictions:
        metrics["labels"] = labels
        metrics["predictions"] = predictions
    return metrics


def train_model(
    model: nn.Module,
    train_loader: Loader,
    val_loader: Loader,
    config: TrainingConfig,
    device: torch.device,
) -> TrainingResult:
    """Train with validation-loss early stopping and restore the best epoch."""

    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    history: list[dict[str, float]] = []
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_count = 0
        for image, audio, label in train_loader:
            image = image.to(device)
            audio = audio.to(device)
            label = label.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(image, audio)
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * len(label)
            train_correct += int((logits.argmax(dim=1) == label).sum().item())
            train_count += len(label)

        val_metrics = evaluate(model, val_loader, device)
        val_loss = cast(float, val_metrics["loss"])
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss / max(train_count, 1),
            "train_accuracy": train_correct / max(train_count, 1),
            "val_loss": val_loss,
            "val_accuracy": cast(float, val_metrics["accuracy"]),
        }
        history.append(row)
        print(
            f"epoch={epoch:02d} train_loss={row['train_loss']:.4f} "
            f"val_loss={val_loss:.4f} val_acc={row['val_accuracy']:.4f}"
        )

        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                print(f"Early stopping after epoch {epoch}")
                break

    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(best_state)
    return TrainingResult(history, best_epoch, best_loss)
