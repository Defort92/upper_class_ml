import json
from pathlib import Path

from lab0_fusion.report import generate_report


def _metric() -> dict[str, object]:
    return {
        "accuracy": 0.5,
        "balanced_accuracy": 0.5,
        "macro_f1": 0.5,
        "loss": 1.0,
        "samples": 10,
        "confusion_matrix": [[1 if row == column else 0 for column in range(10)] for row in range(10)],
    }


def test_report_is_self_contained_html(tmp_path: Path) -> None:
    conditions = {name: _metric() for name in ("clean", "zero_image", "zero_audio", "shuffle_audio")}
    metrics = {
        "models": {
            name: {"parameters": 100, "best_epoch": 1, "conditions": conditions}
            for name in ("image_only", "audio_only", "cross_attention")
        }
    }
    history = {
        name: [{"epoch": 1.0, "val_loss": 1.0}]
        for name in ("image_only", "audio_only", "cross_attention")
    }
    metadata = {
        "seed": 42,
        "device": "cpu",
        "created_utc": "2026-01-01T00:00:00+00:00",
        "git_commit": "abc",
        "data": {"dataset": "test", "scientific_run": False},
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (tmp_path / "history.json").write_text(json.dumps(history), encoding="utf-8")
    (tmp_path / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    report = generate_report(tmp_path)
    text = report.read_text(encoding="utf-8")
    assert "<!doctype html>" in text
    assert "Быстрая проверка" in text
    assert "Лучшая модель: Cross-attention" in text
    assert "Самые частые путаницы" in text
    assert 'href="eda.html"' in text
    assert '<html lang="ru">' in text
    assert "Laboratory" not in text
    assert "\u2014" not in text
    assert "\u0451" not in text.lower()
    assert "https://" not in text
