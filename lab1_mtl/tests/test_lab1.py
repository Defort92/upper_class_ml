from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from lab1_mtl.main import MTLModel, generate_report, load_config, macro_f1, validate_config


def test_smoke_config_and_validation() -> None:
    config = load_config(Path("lab1_mtl/configs/smoke.yaml"))
    assert set(config.modes) == {
        "single_digit",
        "single_parity",
        "mtl_equal",
        "mtl_uncertainty",
    }
    with pytest.raises(ValueError, match="divisible"):
        validate_config(replace(config, d_model=47))


def test_model_outputs_both_tasks() -> None:
    config = load_config(Path("lab1_mtl/configs/smoke.yaml"))
    model = MTLModel(config).eval()
    with torch.inference_mode():
        digit, parity = model(torch.rand(2, 1, 28, 28), torch.rand(2, 1, 112, 112))
    assert digit.shape == (2, 10)
    assert parity.shape == (2, 2)


def test_macro_f1_known_case() -> None:
    assert macro_f1([0, 0, 1, 1], [0, 1, 1, 1], 2) == pytest.approx(0.7333333333)


def test_report_is_self_contained(tmp_path: Path) -> None:
    config = load_config(Path("lab1_mtl/configs/smoke.yaml"))
    metrics = {
        mode: {
            "digit_accuracy": 0.6,
            "parity_accuracy": 0.8,
            "digit_weight": 1.0,
            "parity_weight": 1.0,
        }
        for mode in config.modes
    }
    histories = {mode: [{"epoch": 1.0}] for mode in config.modes}
    best_epochs = {mode: 1 for mode in config.modes}
    report = generate_report(tmp_path, config, metrics, histories, best_epochs)
    text = report.read_text(encoding="utf-8")
    assert "<!doctype html>" in text
    assert "Перенос относительно однозадачного режима" in text
    assert '<html lang="ru">' in text
    assert "Laboratory" not in text
    assert "\u2014" not in text
    assert "\u0451" not in text.lower()
    assert "https://" not in text
