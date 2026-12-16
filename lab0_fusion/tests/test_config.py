from pathlib import Path

import pytest
from lab0_fusion.config import load_config


def test_load_smoke_config() -> None:
    config = load_config(Path("lab0_fusion/configs/smoke.yaml"))
    assert config.data.source == "synthetic"
    assert config.training.models[-1] == "cross_attention"
    assert config.model.d_model % config.model.num_heads == 0


def test_invalid_embedding_dimension_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("model:\n  d_model: 30\n  num_heads: 4\n", encoding="utf-8")
    with pytest.raises(ValueError, match="divisible"):
        load_config(path)
