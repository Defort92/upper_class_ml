"""Компактный разведочный анализ данных AV-MNIST."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any, TypedDict, cast

import numpy as np
import numpy.typing as npt

from lab0_fusion.eda_page import render_eda_page

Array = npt.NDArray[np.generic]
IntArray = npt.NDArray[np.int64]


class ArrayStats(TypedDict):
    """Форма и выборочная статистика значений одного сохраненного массива."""

    shape: list[int]
    dtype: str
    sampled_examples: int
    min: float
    max: float
    mean: float
    std: float


def _load_array(path: Path) -> Array:
    return cast(Array, np.load(path, mmap_mode="r"))


def _flatten_labels(values: Array) -> IntArray:
    return np.asarray(values, dtype=np.int64).reshape(-1)


def _class_counts(labels: IntArray) -> list[int]:
    if labels.size == 0:
        return [0] * 10
    if int(labels.min()) < 0 or int(labels.max()) > 9:
        raise ValueError("Метки AV-MNIST должны быть целыми числами от 0 до 9")
    return cast(list[int], np.bincount(labels, minlength=10).astype(int).tolist())


def _sample_stats(values: Array, sample_size: int) -> ArrayStats:
    """Оценка статистики по детерминированным равномерно выбранным примерам."""

    rows = int(values.shape[0])
    count = min(rows, sample_size)
    indices = np.linspace(0, rows - 1, num=count, dtype=np.int64)
    total = 0.0
    squared_total = 0.0
    element_count = 0
    minimum = float("inf")
    maximum = float("-inf")
    for start in range(0, count, 256):
        chunk = np.asarray(values[indices[start : start + 256]], dtype=np.float64)
        total += float(chunk.sum())
        squared_total += float(np.square(chunk).sum())
        element_count += int(chunk.size)
        minimum = min(minimum, float(chunk.min()))
        maximum = max(maximum, float(chunk.max()))
    mean = total / max(element_count, 1)
    variance = max(squared_total / max(element_count, 1) - mean**2, 0.0)
    return {
        "shape": [int(value) for value in values.shape],
        "dtype": str(values.dtype),
        "sampled_examples": count,
        "min": minimum,
        "max": maximum,
        "mean": mean,
        "std": variance**0.5,
    }


def _downsample_audio(values: Array) -> npt.NDArray[np.float64]:
    matrix = np.asarray(values, dtype=np.float64).reshape(112, 112)
    return cast(
        npt.NDArray[np.float64], matrix.reshape(28, 4, 28, 4).mean(axis=(1, 3))
    )


def _heatmap(values: npt.NDArray[np.generic], title: str) -> str:
    matrix = np.asarray(values, dtype=np.float64)
    minimum = float(matrix.min())
    spread = max(float(matrix.max()) - minimum, 1e-12)
    normalized = (matrix - minimum) / spread
    cell = 4
    rects: list[str] = []
    for row_index, row in enumerate(normalized):
        for column_index, value in enumerate(row):
            shade = round(255 * float(value))
            rects.append(
                f'<rect x="{column_index * cell}" y="{row_index * cell}" '
                f'width="{cell}" height="{cell}" fill="rgb({shade},{shade},{shade})"/>'
            )
    width = int(matrix.shape[1]) * cell
    height = int(matrix.shape[0]) * cell
    return (
        f'<figure><figcaption>{html.escape(title)}</figcaption>'
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{html.escape(title)}" shape-rendering="crispEdges">'
        f'{"".join(rects)}</svg></figure>'
    )


def generate_eda(root: Path, output: Path, sample_size: int = 2_000) -> Path:
    """Анализ парных массивов AV-MNIST и создание самодостаточного HTML-отчета."""

    if sample_size < 1:
        raise ValueError("Размер выборки должен быть положительным")
    train_images = _load_array(root / "image" / "train_data.npy")
    test_images = _load_array(root / "image" / "test_data.npy")
    train_audio = _load_array(root / "audio" / "train_data.npy")
    test_audio = _load_array(root / "audio" / "test_data.npy")
    train_labels = _flatten_labels(_load_array(root / "train_labels.npy"))
    test_labels = _flatten_labels(_load_array(root / "test_labels.npy"))

    if len(train_images) != len(train_audio) or len(train_images) != len(train_labels):
        raise ValueError("Число обучающих изображений, аудиозаписей и меток не совпадает")
    if len(test_images) != len(test_audio) or len(test_images) != len(test_labels):
        raise ValueError("Число тестовых изображений, аудиозаписей и меток не совпадает")

    train_counts = _class_counts(train_labels)
    test_counts = _class_counts(test_labels)
    stats = {
        "train images": _sample_stats(train_images, sample_size),
        "train audio": _sample_stats(train_audio, sample_size),
        "test images": _sample_stats(test_images, sample_size),
        "test audio": _sample_stats(test_audio, sample_size),
    }
    first_indices = [int(np.flatnonzero(train_labels == digit)[0]) for digit in range(10)]
    examples = []
    for digit, index in enumerate(first_indices):
        image_matrix = np.asarray(train_images[index], dtype=np.float64).reshape(28, 28)
        audio_matrix = _downsample_audio(train_audio[index])
        examples.append(
            f'<article class="example"><h3>Цифра {digit}</h3><div class="pair">'
            f'{_heatmap(image_matrix, "Изображение 28 x 28")}'
            f'{_heatmap(audio_matrix, "Аудиоспектрограмма 112 x 112, показана как 28 x 28")}'
            "</div></article>"
        )

    train_imbalance = (max(train_counts) - min(train_counts)) / max(
        sum(train_counts) / 10, 1
    )
    test_imbalance = (max(test_counts) - min(test_counts)) / max(
        sum(test_counts) / 10, 1
    )
    payload: dict[str, Any] = {
        "dataset": "AV-MNIST",
        "train_examples": len(train_labels),
        "test_examples": len(test_labels),
        "train_class_counts": train_counts,
        "test_class_counts": test_counts,
        "train_relative_spread": train_imbalance,
        "test_relative_spread": test_imbalance,
        "statistics": stats,
        "sample_indices": first_indices,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    json_path = output.with_name("eda_metrics.json")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return render_eda_page(output, payload, examples)


def main() -> None:
    """Точка входа CLI для воспроизводимого отчета разведочного анализа."""

    from lab0_fusion.data import ensure_avmnist

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("lab0_fusion/data/avmnist"))
    parser.add_argument("--output", type=Path, default=Path("lab0_fusion/reports/eda.html"))
    parser.add_argument("--sample-size", type=int, default=2_000)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args()
    ensure_avmnist(args.data_root, allow_download=not args.no_download)
    report = generate_eda(args.data_root, args.output, args.sample_size)
    print(f"Отчет разведочного анализа сохранен в {report}")


if __name__ == "__main__":
    main()
