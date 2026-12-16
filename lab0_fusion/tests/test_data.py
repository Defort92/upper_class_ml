import io
import tarfile
from pathlib import Path

import pytest
import torch

from lab0_fusion.data import SyntheticAVDigits, _safe_extract


def test_synthetic_smoke_data_is_deterministic_and_aligned() -> None:
    first = SyntheticAVDigits(size=20, seed=7)
    second = SyntheticAVDigits(size=20, seed=7)
    image, audio, label = first[13]
    assert image.shape == (1, 28, 28)
    assert audio.shape == (1, 112, 112)
    assert int(label) == 3
    assert torch.equal(first.images, second.images)
    assert torch.equal(first.audio, second.audio)


def test_safe_extract_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "malicious.tar.gz"
    payload = b"must not escape"
    with tarfile.open(archive, "w:gz") as handle:
        member = tarfile.TarInfo("../escaped.txt")
        member.size = len(payload)
        handle.addfile(member, io.BytesIO(payload))

    with pytest.raises(ValueError, match="Unsafe path"):
        _safe_extract(archive, tmp_path / "destination")
    assert not (tmp_path / "escaped.txt").exists()
