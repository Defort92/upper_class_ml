from pathlib import Path

import numpy as np
from lab0_fusion.eda import _class_counts, generate_eda


def test_class_counts_cover_all_digits() -> None:
    labels = np.arange(20, dtype=np.int64) % 10
    assert _class_counts(labels) == [2] * 10


def test_generate_eda_report(tmp_path: Path) -> None:
    root = tmp_path / "avmnist"
    (root / "image").mkdir(parents=True)
    (root / "audio").mkdir()
    labels = np.arange(20, dtype=np.int64) % 10
    images = np.zeros((20, 28, 28), dtype=np.uint8)
    audio = np.zeros((20, 112, 112), dtype=np.uint8)
    for index, label in enumerate(labels):
        images[index, label : label + 2, label : label + 2] = 255
        audio[index, label * 10 : label * 10 + 4, :] = 255
    for split in ("train", "test"):
        np.save(root / "image" / f"{split}_data.npy", images)
        np.save(root / "audio" / f"{split}_data.npy", audio)
        np.save(root / f"{split}_labels.npy", labels)

    output = generate_eda(root, tmp_path / "eda.html", sample_size=10)

    page = output.read_text(encoding="utf-8")
    assert "Разведочный анализ данных AV-MNIST" in page
    assert "Примеры пар для каждого класса" in page
    assert "Доля каждого класса внутри разбиения" in page
    assert 'href="latest.html"' in page
    assert '<html lang="ru">' in page
    assert "\u2014" not in page
    assert "\u0451" not in page.lower()
    assert (tmp_path / "eda_metrics.json").is_file()
