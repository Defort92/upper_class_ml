from __future__ import annotations

import csv
import json
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch
import yaml

from lab0_fusion.config import ExperimentConfig
from lab0_fusion.data import DataBundle, build_dataloaders
from lab0_fusion.model import CrossAttentionClassifier, build_model, count_parameters
from lab0_fusion.report import generate_report
from lab0_fusion.training import Corruption, evaluate, seed_everything, select_device, train_model

CORRUPTIONS: tuple[Corruption, ...] = ("clean", "zero_image", "zero_audio", "shuffle_audio")


def _git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return "unavailable"


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _create_run_dir(config: ExperimentConfig) -> Path:
    root = Path(config.output.root)
    root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    safe_name = "".join(character if character.isalnum() or character in "-_" else "-" for character in config.run_name)
    run_dir = root / f"{timestamp}-{safe_name}"
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir


def _save_predictions(
    path: Path, predictions_by_model: dict[str, tuple[list[int], list[int]]]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "sample_index", "target", "prediction"])
        for model_name, (labels, predictions) in predictions_by_model.items():
            for index, (label, prediction) in enumerate(zip(labels, predictions, strict=True)):
                writer.writerow([model_name, index, label, prediction])


def _attention_summary(
    model: CrossAttentionClassifier, data: DataBundle, device: torch.device
) -> dict[str, object]:
    image, audio, _ = next(iter(data.test))
    model.eval()
    with torch.inference_mode():
        output = model.forward_with_attention(image.to(device), audio.to(device))
    image_to_audio = output.image_queries_audio.mean(dim=(0, 1)).cpu()
    audio_to_image = output.audio_queries_image.mean(dim=(0, 1)).cpu()
    return {
        "description": "Mean over the first test batch and all heads",
        "image_queries_audio": image_to_audio.tolist(),
        "audio_queries_image": audio_to_image.tolist(),
    }


def _metadata(
    config: ExperimentConfig, data: DataBundle, device: torch.device
) -> dict[str, object]:
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "seed": config.seed,
        "device": str(device),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git_commit": _git_commit(),
        "data": data.metadata,
    }


def run_experiment(config: ExperimentConfig) -> Path:
    seed_everything(config.seed)
    device = select_device(config.training.device)
    run_dir = _create_run_dir(config)
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8"
    )
    print(f"Artifacts: {run_dir}")
    print(f"Device: {device}")
    data = build_dataloaders(config.data, config.training.batch_size, config.seed)
    metadata = _metadata(config, data, device)
    _write_json(run_dir / "run_metadata.json", metadata)

    all_metrics: dict[str, Any] = {"models": {}}
    histories: dict[str, object] = {}
    predictions_by_model: dict[str, tuple[list[int], list[int]]] = {}

    for model_index, model_name in enumerate(config.training.models):
        seed_everything(config.seed + model_index)
        print(f"\n=== {model_name} ===")
        model = build_model(model_name, config.model)
        training_result = train_model(
            model, data.train, data.val, config.training, device
        )
        histories[model_name] = training_result.history
        conditions: dict[str, object] = {}
        for corruption in CORRUPTIONS:
            result = evaluate(
                model,
                data.test,
                device,
                corruption,
                include_predictions=corruption == "clean",
            )
            if corruption == "clean":
                labels = cast(list[int], result.pop("labels"))
                predictions = cast(list[int], result.pop("predictions"))
                predictions_by_model[model_name] = (labels, predictions)
            conditions[corruption] = result
            accuracy = cast(float, result["accuracy"])
            macro_f1 = cast(float, result["macro_f1"])
            print(
                f"{corruption:>13}: accuracy={accuracy:.4f} "
                f"macro_f1={macro_f1:.4f}"
            )

        all_metrics["models"][model_name] = {
            "parameters": count_parameters(model),
            "best_epoch": training_result.best_epoch,
            "best_val_loss": training_result.best_val_loss,
            "conditions": conditions,
        }
        if config.output.save_checkpoints:
            torch.save(
                {
                    "model_name": model_name,
                    "model_config": config.model.__dict__,
                    "state_dict": model.state_dict(),
                },
                run_dir / f"{model_name}.pt",
            )
        if model_name == "cross_attention":
            cross_model = cast(CrossAttentionClassifier, model)
            _write_json(run_dir / "attention.json", _attention_summary(cross_model, data, device))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    _write_json(run_dir / "metrics.json", all_metrics)
    _write_json(run_dir / "history.json", histories)
    _save_predictions(run_dir / "test_predictions.csv", predictions_by_model)
    report_path = generate_report(run_dir)
    published_root = Path(config.output.report_root)
    published_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(report_path, published_root / "latest.html")
    shutil.copy2(run_dir / "metrics.json", published_root / "latest_metrics.json")
    shutil.copy2(run_dir / "metrics.json", published_root / "metrics.json")
    shutil.copy2(run_dir / "resolved_config.yaml", published_root / "resolved_config.yaml")
    shutil.copy2(run_dir / "test_predictions.csv", published_root / "test_predictions.csv")
    (run_dir / "SUCCESS").write_text("ok\n", encoding="utf-8")
    (Path(config.output.root) / "latest_run.txt").write_text(
        run_dir.name, encoding="utf-8"
    )
    print(f"\nReport: {report_path}")
    return run_dir
