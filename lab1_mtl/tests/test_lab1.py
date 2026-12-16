from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from lab1_mtl.main import (
    AVMNIST,
    MTLModel,
    evaluate,
    generate_report,
    load_config,
    macro_f1,
    rotate_images,
    validate_config,
)


def test_smoke_config_and_validation() -> None:
    config = load_config(Path("lab1_mtl/configs/smoke.yaml"))
    assert set(config.modes) == {
        "single_digit",
        "single_angle",
        "mtl_equal",
        "mtl_uncertainty",
    }
    with pytest.raises(ValueError, match="divisible"):
        validate_config(replace(config, d_model=47))


def test_model_outputs_both_tasks() -> None:
    config = load_config(Path("lab1_mtl/configs/smoke.yaml"))
    model = MTLModel(config).eval()
    with torch.inference_mode():
        digit, angle = model(torch.rand(2, 1, 28, 28), torch.rand(2, 1, 112, 112))
    assert digit.shape == (2, 10)
    assert angle.shape == (2,)
    assert torch.all(angle.abs() <= config.max_angle_deg)


def test_macro_f1_known_case() -> None:
    assert macro_f1([0, 0, 1, 1], [0, 1, 1, 1], 2) == pytest.approx(0.7333333333)


def test_report_is_self_contained(tmp_path: Path) -> None:
    config = load_config(Path("lab1_mtl/configs/smoke.yaml"))
    metrics = {
        mode: {
            "digit_accuracy": 0.6,
            "digit_macro_f1": 0.58,
            "angle_mae_deg": 12.0 if mode == "single_angle" else 10.5,
            "angle_rmse_deg": 15.0,
            "digit_weight": 1.0,
            "angle_weight": 1.0,
        }
        for mode in config.modes
    }
    best_epochs = {mode: 1 for mode in config.modes}
    report = generate_report(tmp_path, config, metrics, 22.5, best_epochs)
    text = report.read_text(encoding="utf-8")
    assert "снижение MAE угла +1.50°" in text
    assert "<!doctype html>" in text
    assert "Перенос относительно однозадачного режима" in text
    assert '<html lang="ru">' in text
    assert "Laboratory" not in text
    assert "\u2014" not in text
    assert "\u0451" not in text.lower()
    assert "https://" not in text


def test_rotation_direction_and_identity() -> None:
    images = torch.zeros(3, 1, 5, 5)
    images[:, 0, 2, 3] = 1
    rotated = rotate_images(images, torch.tensor([0.0, 90.0, -90.0]))
    for i, turns in enumerate([0, 1, -1]):
        torch.testing.assert_close(rotated[i], torch.rot90(images[i], turns, (1, 2)))


def test_fixed_angles_and_unchanged_audio(tmp_path: Path) -> None:
    (tmp_path / "image").mkdir()
    (tmp_path / "audio").mkdir()
    pixels = np.zeros((2, 28, 28), dtype=np.uint8)
    pixels[:, 10, 20] = 255
    np.save(tmp_path / "image/train_data.npy", pixels)
    np.save(tmp_path / "audio/train_data.npy", np.full((2, 112, 112), 255, dtype=np.uint8))
    np.save(tmp_path / "train_labels.npy", [7, 7])
    dataset = AVMNIST(tmp_path, "train", 2, 42, 45)
    repeat = AVMNIST(tmp_path, "train", 2, 42, 45)
    image, audio, digit, angle = dataset[0]
    assert digit.item() == 7 and torch.all(audio == 1)
    assert -45 <= angle <= 45 and angle != dataset[1][3]
    torch.testing.assert_close(dataset[0], repeat[0])
    original = torch.tensor(pixels[:1], dtype=torch.float32).unsqueeze(1) / 255
    torch.testing.assert_close(image, rotate_images(original, angle.view(1))[0])


def test_degree_metrics_and_normalized_loss() -> None:
    config = load_config(Path("lab1_mtl/configs/smoke.yaml"))
    model = MTLModel(config)
    with torch.no_grad():
        for param in model.angle_head.parameters():
            param.zero_()
    dataset = torch.utils.data.TensorDataset(
        torch.zeros(2, 1, 28, 28), torch.zeros(2, 1, 112, 112),
        torch.tensor([2, 3]), torch.tensor([-3.0, 4.0]),
    )
    metrics = evaluate(model, torch.utils.data.DataLoader(dataset), torch.device("cpu"), "single_angle")
    assert "digit_accuracy" not in metrics
    assert metrics["angle_mae_deg"] == 3.5
    assert metrics["angle_rmse_deg"] == pytest.approx(12.5**0.5)
    assert metrics["angle_loss"] == pytest.approx(12.5 / config.max_angle_deg**2)
