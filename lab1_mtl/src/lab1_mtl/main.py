"""Train single-task and multi-task AV-MNIST models and build an HTML report."""

from __future__ import annotations

import argparse
import copy
import json
import random
import shutil
import tarfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import gdown
import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

Mode = Literal["single_digit", "single_angle", "mtl_equal", "mtl_uncertainty"]
AVMNIST_GDRIVE_ID = "1KvKynJJca5tDtI5Mmp6CoRh9pQywH8Xp"


@dataclass(frozen=True)
class Config:
    run_name: str
    seed: int
    data_root: str
    download: bool
    train_limit: int
    val_limit: int
    test_limit: int
    batch_size: int
    epochs: int
    patience: int
    learning_rate: float
    weight_decay: float
    d_model: int
    num_heads: int
    dropout: float
    max_angle_deg: float
    image_patch: int
    audio_patch: int
    modes: list[Mode]
    device: str
    output_root: str
    report_root: str


def load_config(path: Path) -> Config:
    raw_obj = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw_obj, dict):
        raise ValueError("Configuration root must be a mapping")
    raw = cast(dict[str, Any], raw_obj)
    modes_obj = raw.get("modes")
    if not isinstance(modes_obj, list) or not all(isinstance(item, str) for item in modes_obj):
        raise ValueError("modes must be a list of strings")
    config = Config(**raw)
    validate_config(config)
    return config


def validate_config(config: Config) -> None:
    """Reject settings that cannot define a valid MTL experiment."""

    allowed: set[str] = {"single_digit", "single_angle", "mtl_equal", "mtl_uncertainty"}
    if len(config.modes) != len(allowed) or set(config.modes) != allowed:
        raise ValueError(f"modes must contain exactly {sorted(allowed)}")
    if not 0 < config.max_angle_deg <= 90:
        raise ValueError("max_angle_deg must be in (0, 90]")
    if config.d_model % config.num_heads:
        raise ValueError("d_model must be divisible by num_heads")
    if min(config.train_limit, config.val_limit, config.test_limit) < 1:
        raise ValueError("dataset limits must be positive")
    if config.train_limit > 55000 or config.val_limit > 5000 or config.test_limit > 10000:
        raise ValueError("dataset limits exceed AV-MNIST split sizes")
    if config.epochs < 1 or config.batch_size < 1 or config.patience < 1:
        raise ValueError("epochs, batch_size and patience must be positive")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def required_files(root: Path) -> list[Path]:
    return [
        root / "image/train_data.npy",
        root / "image/test_data.npy",
        root / "audio/train_data.npy",
        root / "audio/test_data.npy",
        root / "train_labels.npy",
        root / "test_labels.npy",
    ]


def ensure_avmnist(root: Path, allow_download: bool) -> None:
    if all(path.is_file() for path in required_files(root)):
        return
    if not allow_download:
        raise FileNotFoundError(f"AV-MNIST отсутствует в {root}")
    root.parent.mkdir(parents=True, exist_ok=True)
    archive = root.parent / "avmnist.tar.gz"
    if not archive.is_file():
        print("Загрузка AV-MNIST...")
        if gdown.download(id=AVMNIST_GDRIVE_ID, output=str(archive), quiet=False) is None:
            raise RuntimeError("Ошибка загрузки AV-MNIST")
    print("Распаковка AV-MNIST...")
    destination = root.parent.resolve()
    with tarfile.open(archive, "r|gz") as handle:
        for member in handle:
            target = (root.parent / member.name).resolve()
            if destination not in target.parents and target != destination:
                raise ValueError(f"Unsafe archive member: {member.name}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported archive member: {member.name}")
            handle.extract(member, root.parent)
    missing = [str(path) for path in required_files(root) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Incomplete AV-MNIST: " + ", ".join(missing))


Sample = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def rotate_images(images: torch.Tensor, degrees: torch.Tensor) -> torch.Tensor:
    """Rotate square images counterclockwise about their centers."""
    radians = torch.deg2rad(degrees)
    c, s = radians.cos(), radians.sin()
    zero = torch.zeros_like(c)
    theta = torch.stack((c, -s, zero, s, c, zero), dim=1).reshape(-1, 2, 3)
    grid = nn.functional.affine_grid(theta, list(images.size()), align_corners=False)
    return nn.functional.grid_sample(images, grid, padding_mode="border", align_corners=False)


class AVMNIST(Dataset[Sample]):
    def __init__(self, root: Path, split: str, limit: int, seed: int, max_angle_deg: float) -> None:
        train = split in {"train", "val"}
        stem = "train" if train else "test"
        images = np.load(root / f"image/{stem}_data.npy", mmap_mode="r")
        self.audio = np.load(root / f"audio/{stem}_data.npy", mmap_mode="r")
        self.labels = np.load(root / f"{stem}_labels.npy", mmap_mode="r")
        if split == "train":
            self.start, available = 0, 55_000
        elif split == "val":
            self.start, available = 55_000, 5_000
        else:
            self.start, available = 0, 10_000
        self.length = min(limit, available, len(self.labels) - self.start)
        generator = torch.Generator().manual_seed(seed + {"train": 0, "val": 1, "test": 2}[split])
        self.angles = torch.empty(self.length).uniform_(-max_angle_deg, max_angle_deg, generator=generator)
        # Cache the same rotated inputs for every epoch and training mode.
        pixels = torch.tensor(images[self.start : self.start + self.length], dtype=torch.float32)
        self.images = rotate_images(pixels.reshape(-1, 1, 28, 28).div_(255), self.angles)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> Sample:
        source = self.start + index
        audio = torch.from_numpy(
            np.array(self.audio[source], dtype=np.float32, copy=True).reshape(1, 112, 112)
        ).div_(255.0)
        label = torch.tensor(int(self.labels[source]), dtype=torch.long)
        return self.images[index], audio, label, self.angles[index]


class PatchEncoder(nn.Module):
    def __init__(self, patch: int, d_model: int, tokens: int, dropout: float) -> None:
        super().__init__()
        self.projection = nn.Conv2d(1, d_model, kernel_size=patch, stride=patch)
        self.position = nn.Parameter(torch.empty(1, tokens, d_model))
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        tokens = self.projection(values).flatten(2).transpose(1, 2)
        return cast(
            torch.Tensor,
            self.dropout(self.norm(tokens + self.position[:, : tokens.shape[1]])),
        )


class AttentionPool(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(tokens), dim=1)
        return torch.sum(weights * tokens, dim=1)


class MTLModel(nn.Module):
    """Shared bidirectional cross-attention trunk with two task heads."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        d = config.d_model
        self.image_encoder = PatchEncoder(
            config.image_patch, d, (28 // config.image_patch) ** 2, config.dropout
        )
        self.audio_encoder = PatchEncoder(
            config.audio_patch, d, (112 // config.audio_patch) ** 2, config.dropout
        )
        self.image_to_audio = nn.MultiheadAttention(
            d, config.num_heads, config.dropout, batch_first=True
        )
        self.audio_to_image = nn.MultiheadAttention(
            d, config.num_heads, config.dropout, batch_first=True
        )
        self.image_norm = nn.LayerNorm(d)
        self.audio_norm = nn.LayerNorm(d)
        self.image_pool = AttentionPool(d)
        self.audio_pool = AttentionPool(d)
        self.joint_norm = nn.LayerNorm(d)
        self.digit_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 10))
        self.angle_head = nn.Sequential(nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1), nn.Tanh())
        self.max_angle_deg = config.max_angle_deg
        self.log_variances = nn.Parameter(torch.zeros(2))

    def task_weights(self, mode: Mode) -> dict[str, float]:
        digit, angle = torch.exp(-self.log_variances.detach()).tolist()
        return {
            "digit_weight": 0.0 if mode == "single_angle" else digit,
            "angle_weight": 0.0 if mode == "single_digit" else angle,
        }

    def trunk(self, image: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        image_tokens = self.image_encoder(image)
        audio_tokens = self.audio_encoder(audio)
        image_context, _ = self.image_to_audio(image_tokens, audio_tokens, audio_tokens)
        audio_context, _ = self.audio_to_image(audio_tokens, image_tokens, image_tokens)
        image_summary = self.image_pool(self.image_norm(image_tokens + image_context))
        audio_summary = self.audio_pool(self.audio_norm(audio_tokens + audio_context))
        return cast(
            torch.Tensor,
            self.joint_norm(image_summary + audio_summary + image_summary * audio_summary),
        )

    def forward(self, image: torch.Tensor, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        joint = self.trunk(image, audio)
        return self.digit_head(joint), self.angle_head(joint).squeeze(-1) * self.max_angle_deg


def macro_f1(labels: list[int], predictions: list[int], classes: int) -> float:
    values: list[float] = []
    for cls in range(classes):
        tp = sum(a == cls and b == cls for a, b in zip(labels, predictions, strict=True))
        fp = sum(a != cls and b == cls for a, b in zip(labels, predictions, strict=True))
        fn = sum(a == cls and b != cls for a, b in zip(labels, predictions, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(np.mean(values))


def evaluate(
    model: MTLModel,
    loader: DataLoader[Sample],
    device: torch.device,
    mode: Mode,
) -> dict[str, float]:
    model.eval()
    digit_labels: list[int] = []
    digit_predictions: list[int] = []
    absolute_error = 0.0
    digit_loss = 0.0
    angle_loss = 0.0
    with torch.inference_mode():
        for image, audio, label, angle in loader:
            image, audio, label = image.to(device), audio.to(device), label.to(device)
            digit_logits, angle_pred = model(image, audio)
            error = angle_pred - angle.to(device)
            digit_loss += float(nn.functional.cross_entropy(digit_logits, label, reduction="sum"))
            angle_loss += float(error.square().sum())
            absolute_error += float(error.abs().sum())
            digit_labels.extend(label.cpu().tolist())
            digit_predictions.extend(digit_logits.argmax(1).cpu().tolist())
    digit_acc = float(np.mean(np.equal(digit_labels, digit_predictions)))
    mse = angle_loss / len(digit_labels)
    results = {
        "digit_loss": digit_loss / len(digit_labels),
        "angle_loss": mse / model.max_angle_deg**2,
        "digit_accuracy": digit_acc,
        "digit_macro_f1": macro_f1(digit_labels, digit_predictions, 10),
        "angle_mae_deg": absolute_error / len(digit_labels),
        "angle_rmse_deg": mse**0.5,
    }
    if mode.startswith("single_"):
        task = mode.removeprefix("single_")
        return {key: value for key, value in results.items() if key.startswith(task + "_")}
    return results


def describe_metrics(metrics: dict[str, float]) -> str:
    fields = []
    if "digit_accuracy" in metrics:
        fields.append(f"точность_цифр={metrics['digit_accuracy']:.4f}")
    if "angle_mae_deg" in metrics:
        fields.append(f"MAE_угла_град={metrics['angle_mae_deg']:.4f}")
    return " ".join(fields)


def train_mode(
    mode: Mode,
    config: Config,
    train_loader: DataLoader[Sample],
    val_loader: DataLoader[Sample],
    device: torch.device,
) -> tuple[MTLModel, list[dict[str, float]], int]:
    model = MTLModel(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    best_score = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        running = 0.0
        count = 0
        for image, audio, digit_target, angle in train_loader:
            image = image.to(device)
            audio = audio.to(device)
            digit_target = digit_target.to(device)
            optimizer.zero_grad(set_to_none=True)
            digit_logits, angle_pred = model(image, audio)
            digit_loss = nn.functional.cross_entropy(digit_logits, digit_target)
            angle_loss = ((angle_pred - angle.to(device)) / config.max_angle_deg).square().mean()
            if mode == "single_digit":
                loss = digit_loss
            elif mode == "single_angle":
                loss = angle_loss
            elif mode == "mtl_equal":
                loss = digit_loss + angle_loss
            else:
                precision = torch.exp(-model.log_variances)
                loss = (
                    precision[0] * digit_loss
                    + model.log_variances[0]
                    + precision[1] * angle_loss
                    + model.log_variances[1]
                )
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            running += float(loss.item()) * len(image)
            count += len(image)

        val = evaluate(model, val_loader, device, mode)
        if mode == "single_digit":
            score = val["digit_loss"]
        elif mode == "single_angle":
            score = val["angle_loss"]
        else:
            score = val["digit_loss"] + val["angle_loss"]
        row = {
            "epoch": float(epoch),
            "train_objective": running / count,
            **val,
            **model.task_weights(mode),
        }
        history.append(row)
        print(
            f"{mode:>18} эпоха={epoch:02d} целевая_функция={row['train_objective']:.4f} "
            f"{describe_metrics(val)}"
        )
        if score < best_score - 1e-5:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    if best_state is None:
        raise RuntimeError("No checkpoint was produced")
    model.load_state_dict(best_state)
    return model, history, best_epoch


def bar_chart(values: dict[str, float], title: str) -> str:
    width, height = 720, 280
    names = list(values)
    step = 620 / max(len(names), 1)
    bars: list[str] = []
    for index, name in enumerate(names):
        value = values[name]
        x = 70 + index * step + step * 0.15
        bar_width = step * 0.7
        bar_height = value * 180 / max(1.0, max(values.values()))
        y = 225 - bar_height
        bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" height="{bar_height:.1f}" rx="4"/>'
            f'<text x="{x + bar_width/2:.1f}" y="{y-7:.1f}" text-anchor="middle">{value:.3f}</text>'
            f'<text x="{x + bar_width/2:.1f}" y="250" text-anchor="middle">{name}</text>'
        )
    return (
        f'<svg viewBox="0 0 {width} {height}"><text x="360" y="22" text-anchor="middle" class="title">{title}</text>'
        '<line x1="60" y1="45" x2="60" y2="225"/><line x1="60" y1="225" x2="700" y2="225"/>'
        + "".join(bars)
        + "</svg>"
    )


def generate_report(
    run_dir: Path,
    config: Config,
    metrics: dict[str, dict[str, float]],
    zero_mae_deg: float,
    best_epochs: dict[str, int],
) -> Path:
    digit_single = metrics["single_digit"]["digit_accuracy"]
    angle_single = metrics["single_angle"]["angle_mae_deg"]
    rows: list[str] = []
    for mode in config.modes:
        result = metrics[mode]
        digit = "-" if mode == "single_angle" else f"{result['digit_accuracy']:.4f}"
        angle = "-" if mode == "single_digit" else f"{result['angle_mae_deg']:.4f}"
        f1 = "-" if mode == "single_angle" else f"{result['digit_macro_f1']:.4f}"
        rmse = "-" if mode == "single_digit" else f"{result['angle_rmse_deg']:.2f}"
        rows.append(
            f"<tr><td>{mode}</td><td>{digit}</td><td>{f1}</td><td>{angle}</td><td>{rmse}</td><td>{best_epochs[mode]}</td>"
            f"<td>{result['digit_weight']:.3f}</td><td>{result['angle_weight']:.3f}</td></tr>"
        )
    transfers = []
    for mode in ("mtl_equal", "mtl_uncertainty"):
        transfers.append(
            f"<li><b>{mode}</b>: перенос для цифры {(metrics[mode]['digit_accuracy']-digit_single)*100:+.2f} п.п.; "
            f"снижение MAE угла {angle_single - metrics[mode]['angle_mae_deg']:+.2f}°.</li>"
        )
    digit_chart = bar_chart(
        {m: metrics[m]["digit_accuracy"] for m in config.modes if m != "single_angle"},
        "Точность классификации цифр",
    )
    angle_chart = bar_chart(
        {m: metrics[m]["angle_mae_deg"] for m in config.modes if m != "single_digit"},
        "Средняя абсолютная ошибка угла (градусы, меньше лучше)",
    )
    html = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Отчет по лабораторной работе 1: многозадачное обучение</title><style>
body{{margin:0;background:#08121f;color:#e5edf7;font:15px/1.5 system-ui}}main{{max-width:1050px;margin:auto;padding:35px 20px}}
section{{background:#111f31;border:1px solid #263a51;border-radius:14px;padding:20px;margin:18px 0}}h1{{margin-bottom:4px}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:9px;border-bottom:1px solid #2a3e55;text-align:right}}th:first-child,td:first-child{{text-align:left}}
svg{{width:100%;max-width:720px;background:#0b1727;border-radius:10px}}svg rect{{fill:#60a5fa}}svg line{{stroke:#789}}svg text{{fill:#dce7f5;font-size:11px}}svg .title{{font-size:15px;font-weight:700}}
.accent{{color:#34d399}}code{{color:#a7f3d0}}</style></head><body><main>
<h1>Лабораторная работа 1: многозадачное обучение</h1><p>AV-MNIST · двунаправленное перекрестное внимание · начальное значение {config.seed}</p>
<section><h2>Задачи</h2><p><b>Основная:</b> распознавание цифр по 10 классам. <b>Вспомогательная:</b> регрессия угла поворота изображения. Для каждого примера угол выбран равномерно от -{config.max_angle_deg:g}° до +{config.max_angle_deg:g}°. Положительный угол означает поворот против часовой стрелки. Спектрограмма и метка цифры сохранены.</p><p>Обучение / валидация / тест: {config.train_limit} / {config.val_limit} / {config.test_limit} примеров.</p></section>
<section><h2>Результаты на тестовой выборке</h2><table><thead><tr><th>Режим</th><th>Точность по цифрам</th><th>Macro-F1</th><th>MAE угла, °</th><th>RMSE угла, °</th><th>Лучшая эпоха</th><th>Коэффициент цифр</th><th>Коэффициент угла</th></tr></thead><tbody>{''.join(rows)}</tbody></table></section>
<section>{digit_chart}{angle_chart}<p>Если всегда предсказывать 0°, средняя абсолютная ошибка на тестовой выборке составит {zero_mae_deg:.2f}°.</p></section>
<section><h2>Перенос относительно однозадачного режима</h2><ul>{''.join(transfers)}</ul><p>Для цифры сравниваем прирост точности, для угла вычитаем MAE совместной модели из MAE однозадачной. Положительные значения означают улучшение.</p></section>
<section><h2>Метод</h2><p>Для цифры используем перекрестную энтропию, для угла усредняем квадрат ошибки, деленной на {config.max_angle_deg:g}°. При равных весах используется <code>L = L_digit + L_angle</code>. Взвешивание по неопределенности обучает две логарифмические дисперсии и использует <code>exp(-s_i)L_i + s_i</code>. Разбиение данных и входная основа одинаковы во всех режимах.</p></section>
</main></body></html>"""
    output = run_dir / "report.html"
    output.write_text(html, encoding="utf-8")
    return output


def run(config: Config) -> Path:
    seed_everything(config.seed)
    device = select_device(config.device)
    data_root = Path(config.data_root)
    ensure_avmnist(data_root, config.download)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        AVMNIST(data_root, "train", config.train_limit, config.seed, config.max_angle_deg),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(
        AVMNIST(data_root, "val", config.val_limit, config.seed, config.max_angle_deg),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_data = AVMNIST(data_root, "test", config.test_limit, config.seed, config.max_angle_deg)
    zero_mae_deg = float(test_data.angles.abs().mean())
    test_loader = DataLoader(
        test_data,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
    )
    root = Path(config.output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{config.run_name}"
    run_dir.mkdir()
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(asdict(config), sort_keys=False), encoding="utf-8"
    )
    metrics: dict[str, dict[str, float]] = {}
    histories: dict[str, list[dict[str, float]]] = {}
    best_epochs: dict[str, int] = {}
    for mode in config.modes:
        seed_everything(config.seed)
        generator.manual_seed(config.seed)
        model, history, best_epoch = train_mode(
            mode, config, train_loader, val_loader, device
        )
        result = evaluate(model, test_loader, device, mode)
        result.update(model.task_weights(mode))
        metrics[mode] = result
        histories[mode] = history
        best_epochs[mode] = best_epoch
        torch.save(model.state_dict(), run_dir / f"{mode}.pt")
        print(f"Тестирование {mode}: {describe_metrics(result)}")
    payload: dict[str, Any] = {
        "device": str(device),
        "zero_mae_deg": zero_mae_deg,
        "data": {"train": config.train_limit, "val": config.val_limit, "test": config.test_limit},
        "best_epochs": best_epochs,
        "models": metrics,
    }
    (run_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (run_dir / "history.json").write_text(
        json.dumps(histories, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_path = generate_report(run_dir, config, metrics, zero_mae_deg, best_epochs)
    published_root = Path(config.report_root)
    published_root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(report_path, published_root / "latest.html")
    shutil.copy2(run_dir / "metrics.json", published_root / "latest_metrics.json")
    shutil.copy2(run_dir / "resolved_config.yaml", published_root / "latest_config.yaml")
    (run_dir / "SUCCESS").write_text("ok\n", encoding="utf-8")
    (root / "latest_run.txt").write_text(run_dir.name, encoding="utf-8")
    print(f"Отчет: {run_dir / 'report.html'}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(load_config(args.config))


if __name__ == "__main__":
    main()
