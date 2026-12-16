import pytest
import torch
from lab0_fusion.config import ModelConfig
from lab0_fusion.model import CrossAttentionClassifier, build_model


@pytest.fixture
def inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return (
        torch.rand(2, 1, 28, 28, generator=generator),
        torch.rand(2, 1, 112, 112, generator=generator),
    )


@pytest.mark.parametrize("name", ["image_only", "audio_only", "cross_attention"])
def test_all_models_return_ten_logits(
    name: str, inputs: tuple[torch.Tensor, torch.Tensor]
) -> None:
    config = ModelConfig(d_model=16, num_heads=4, dropout=0.0)
    model = build_model(name, config)  # type: ignore[arg-type]
    logits = model(*inputs)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


def test_cross_attention_weights_are_probabilities(
    inputs: tuple[torch.Tensor, torch.Tensor],
) -> None:
    config = ModelConfig(d_model=16, num_heads=4, dropout=0.0)
    model = CrossAttentionClassifier(config).eval()
    output = model.forward_with_attention(*inputs)
    assert output.image_queries_audio.shape == (2, 4, 16, 49)
    assert output.audio_queries_image.shape == (2, 4, 49, 16)
    assert torch.allclose(
        output.image_queries_audio.sum(dim=-1),
        torch.ones(2, 4, 16),
        atol=1e-5,
    )


def test_unimodal_baseline_ignores_the_other_modality(
    inputs: tuple[torch.Tensor, torch.Tensor],
) -> None:
    image, audio = inputs
    model = build_model("image_only", ModelConfig(d_model=16, num_heads=4, dropout=0.0)).eval()
    assert torch.equal(model(image, audio), model(image, torch.zeros_like(audio)))
