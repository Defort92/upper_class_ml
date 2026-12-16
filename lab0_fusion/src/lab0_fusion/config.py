"""Typed configuration loading and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import yaml

ModelName = Literal["image_only", "audio_only", "cross_attention"]
DataSource = Literal["avmnist", "synthetic"]
DeviceName = Literal["auto", "cpu", "cuda", "mps"]


@dataclass(frozen=True)
class DataConfig:
    """Dataset settings."""

    source: DataSource = "avmnist"
    root: str = "lab0_fusion/data/avmnist"
    download: bool = True
    train_limit: int | None = 20_000
    val_limit: int | None = 5_000
    test_limit: int | None = 10_000
    num_workers: int = 2


@dataclass(frozen=True)
class ModelConfig:
    """Cross-modal network dimensions."""

    d_model: int = 96
    num_heads: int = 4
    dropout: float = 0.15
    image_patch: int = 7
    audio_patch: int = 16


@dataclass(frozen=True)
class TrainingConfig:
    """Optimizer and execution settings."""

    models: tuple[ModelName, ...] = (
        "image_only",
        "audio_only",
        "cross_attention",
    )
    epochs: int = 8
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 3
    device: DeviceName = "auto"


@dataclass(frozen=True)
class OutputConfig:
    """Artifact settings."""

    root: str = "lab0_fusion/outputs"
    report_root: str = "lab0_fusion/reports"
    save_checkpoints: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    """Complete experiment definition."""

    run_name: str = "avmnist-cross-attention"
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/YAML serializable configuration."""

        return asdict(self)


def _mapping(value: object, section: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Configuration section '{section}' must be a mapping")
    return cast(dict[str, Any], value)


def load_config(path: Path) -> ExperimentConfig:
    """Load a YAML file into validated dataclasses."""

    raw_obj = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw = _mapping(raw_obj, "root")
    data_raw = _mapping(raw.get("data", {}), "data")
    model_raw = _mapping(raw.get("model", {}), "model")
    training_raw = _mapping(raw.get("training", {}), "training")
    output_raw = _mapping(raw.get("output", {}), "output")

    if "models" in training_raw:
        models_obj = training_raw["models"]
        if not isinstance(models_obj, list) or not all(isinstance(item, str) for item in models_obj):
            raise ValueError("training.models must be a list of model names")
        training_raw = {**training_raw, "models": tuple(models_obj)}

    config = ExperimentConfig(
        run_name=str(raw.get("run_name", "avmnist-cross-attention")),
        seed=int(raw.get("seed", 42)),
        data=DataConfig(**data_raw),
        model=ModelConfig(**model_raw),
        training=TrainingConfig(**training_raw),
        output=OutputConfig(**output_raw),
    )
    validate_config(config)
    return config


def validate_config(config: ExperimentConfig) -> None:
    """Reject configurations that would produce invalid or misleading runs."""

    if config.data.source not in {"avmnist", "synthetic"}:
        raise ValueError(f"Unsupported data source: {config.data.source}")
    allowed_models = {"image_only", "audio_only", "cross_attention"}
    unknown = set(config.training.models) - allowed_models
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    if not config.training.models:
        raise ValueError("At least one model must be selected")
    if config.model.d_model % config.model.num_heads != 0:
        raise ValueError("model.d_model must be divisible by model.num_heads")
    if config.training.epochs < 1 or config.training.batch_size < 1:
        raise ValueError("epochs and batch_size must be positive")
    if config.training.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    for name in ("train_limit", "val_limit", "test_limit"):
        limit = getattr(config.data, name)
        if limit is not None and limit < 1:
            raise ValueError(f"data.{name} must be positive or null")
