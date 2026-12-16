"""AV-MNIST download, validation, and typed data loaders."""

from __future__ import annotations

import tarfile
from collections.abc import Sized
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import gdown
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from lab0_fusion.config import DataConfig

AVMNIST_GDRIVE_ID = "1KvKynJJca5tDtI5Mmp6CoRh9pQywH8Xp"
Split = Literal["train", "val", "test"]


@dataclass(frozen=True)
class DataBundle:
    """Three fixed data splits and their provenance."""

    train: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    val: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    test: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    metadata: dict[str, object]


def _required_files(root: Path) -> tuple[Path, ...]:
    return (
        root / "image" / "train_data.npy",
        root / "image" / "test_data.npy",
        root / "audio" / "train_data.npy",
        root / "audio" / "test_data.npy",
        root / "train_labels.npy",
        root / "test_labels.npy",
    )


def validate_avmnist(root: Path) -> None:
    """Validate file presence without loading the complete dataset."""

    missing = [str(path) for path in _required_files(root) if not path.is_file()]
    if missing:
        raise FileNotFoundError("AV-MNIST is incomplete; missing: " + ", ".join(missing))


def _safe_extract(archive: Path, destination: Path) -> None:
    destination_resolved = destination.resolve()
    with tarfile.open(archive, "r|gz") as handle:
        for member in handle:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported entry in dataset archive: {member.name}")
            member_path = (destination / member.name).resolve()
            if destination_resolved not in member_path.parents and member_path != destination_resolved:
                raise ValueError(f"Unsafe path in dataset archive: {member.name}")
            handle.extract(member, destination)


def ensure_avmnist(root: Path, allow_download: bool) -> None:
    """Download the official MultiBench archive when it is absent."""

    try:
        validate_avmnist(root)
        return
    except FileNotFoundError:
        if not allow_download:
            raise

    root.parent.mkdir(parents=True, exist_ok=True)
    archive = root.parent / "avmnist.tar.gz"
    if not archive.is_file():
        print("Downloading AV-MNIST from the official MultiBench Google Drive link...")
        result = gdown.download(id=AVMNIST_GDRIVE_ID, output=str(archive), quiet=False)
        if result is None:
            raise RuntimeError("gdown could not download AV-MNIST")
    print(f"Extracting {archive}...")
    _safe_extract(archive, root.parent)
    validate_avmnist(root)


class AVMNISTDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Memory-mapped aligned image/audio pairs from MultiBench AV-MNIST."""

    def __init__(self, root: Path, split: Split, limit: int | None = None) -> None:
        super().__init__()
        train_split = split in {"train", "val"}
        stem = "train" if train_split else "test"
        images = np.load(root / "image" / f"{stem}_data.npy", mmap_mode="r")
        audio = np.load(root / "audio" / f"{stem}_data.npy", mmap_mode="r")
        labels = np.load(root / f"{stem}_labels.npy", mmap_mode="r")

        if split == "train":
            start, end = 0, 55_000
        elif split == "val":
            start, end = 55_000, 60_000
        else:
            start, end = 0, 10_000
        if limit is not None:
            end = min(end, start + limit)

        self.images = images
        self.audio = audio
        self.labels = labels
        self.start = start
        self.end = end

    def __len__(self) -> int:
        return self.end - self.start

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        source_index = self.start + index
        image_np = np.array(self.images[source_index], dtype=np.float32, copy=True).reshape(1, 28, 28)
        audio_np = np.array(self.audio[source_index], dtype=np.float32, copy=True).reshape(1, 112, 112)
        image = torch.from_numpy(image_np).div_(255.0)
        audio = torch.from_numpy(audio_np).div_(255.0)
        label = torch.tensor(int(self.labels[source_index]), dtype=torch.long)
        return image, audio, label


class SyntheticAVDigits(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Deterministic paired patterns used only for pipeline smoke tests."""

    def __init__(self, size: int, seed: int) -> None:
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.labels = torch.arange(size, dtype=torch.long) % 10
        self.images = torch.randn(size, 1, 28, 28, generator=generator) * 0.08
        self.audio = torch.randn(size, 1, 112, 112, generator=generator) * 0.08
        for index, label_tensor in enumerate(self.labels):
            label = int(label_tensor)
            row = 2 + (label // 5) * 12
            col = 2 + (label % 5) * 5
            self.images[index, :, row : row + 7, col : col + 4] += 0.9
            band = 4 + label * 10
            self.audio[index, :, band : band + 8, 12:100] += 0.7
        self.images.clamp_(0.0, 1.0)
        self.audio.clamp_(0.0, 1.0)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.images[index], self.audio[index], self.labels[index]


def _limit_or_default(value: int | None, default: int) -> int:
    return default if value is None else value


def build_dataloaders(config: DataConfig, batch_size: int, seed: int) -> DataBundle:
    """Create deterministic train/validation/test loaders."""

    generator = torch.Generator().manual_seed(seed)
    if config.source == "avmnist":
        root = Path(config.root)
        ensure_avmnist(root, config.download)
        train_set: Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = AVMNISTDataset(
            root, "train", config.train_limit
        )
        val_set: Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = AVMNISTDataset(
            root, "val", config.val_limit
        )
        test_set: Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = AVMNISTDataset(
            root, "test", config.test_limit
        )
        metadata: dict[str, object] = {
            "dataset": "AV-MNIST",
            "source": "MultiBench",
            "download_file_id": AVMNIST_GDRIVE_ID,
            "scientific_run": True,
        }
    else:
        train_set = SyntheticAVDigits(_limit_or_default(config.train_limit, 96), seed)
        val_set = SyntheticAVDigits(_limit_or_default(config.val_limit, 48), seed + 1)
        test_set = SyntheticAVDigits(_limit_or_default(config.test_limit, 48), seed + 2)
        metadata = {
            "dataset": "SyntheticAVDigits",
            "source": "generated",
            "scientific_run": False,
            "warning": "Smoke-test data; results must not be used as scientific conclusions.",
        }

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=config.num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=False,
    )
    metadata.update(
        {
            "train_samples": len(cast(Sized, train_set)),
            "val_samples": len(cast(Sized, val_set)),
            "test_samples": len(cast(Sized, test_set)),
        }
    )
    return DataBundle(train_loader, val_loader, test_loader, metadata)
