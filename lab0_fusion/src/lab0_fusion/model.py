from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
from torch import nn

from lab0_fusion.config import ModelConfig, ModelName


class PatchEncoder(nn.Module):
    def __init__(self, patch_size: int, d_model: int, max_tokens: int, dropout: float) -> None:
        super().__init__()
        self.projection = nn.Conv2d(1, d_model, kernel_size=patch_size, stride=patch_size)
        self.position = nn.Parameter(torch.empty(1, max_tokens, d_model))
        self.normalization = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, values: torch.Tensor) -> torch.Tensor:

        tokens = self.projection(values).flatten(2).transpose(1, 2)
        if tokens.shape[1] > self.position.shape[1]:
            raise ValueError(
                f"Received {tokens.shape[1]} tokens but encoder supports {self.position.shape[1]}"
            )
        return cast(
            torch.Tensor,
            self.dropout(self.normalization(tokens + self.position[:, : tokens.shape[1]])),
        )


class AttentionPool(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(tokens), dim=1)
        return torch.sum(weights * tokens, dim=1)


class ImageOnlyClassifier(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        image_tokens = (28 // config.image_patch) ** 2
        self.encoder = PatchEncoder(config.image_patch, config.d_model, image_tokens, config.dropout)
        self.pool = AttentionPool(config.d_model)
        self.classifier = nn.Linear(config.d_model, 10)

    def forward(self, image: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        del audio
        return cast(torch.Tensor, self.classifier(self.pool(self.encoder(image))))


class AudioOnlyClassifier(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        audio_tokens = (112 // config.audio_patch) ** 2
        self.encoder = PatchEncoder(config.audio_patch, config.d_model, audio_tokens, config.dropout)
        self.pool = AttentionPool(config.d_model)
        self.classifier = nn.Linear(config.d_model, 10)

    def forward(self, image: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        del image
        return cast(torch.Tensor, self.classifier(self.pool(self.encoder(audio))))


@dataclass(frozen=True)
class CrossAttentionOutput:
    logits: torch.Tensor
    image_queries_audio: torch.Tensor
    audio_queries_image: torch.Tensor


class CrossAttentionClassifier(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        image_tokens = (28 // config.image_patch) ** 2
        audio_tokens = (112 // config.audio_patch) ** 2
        self.image_encoder = PatchEncoder(
            config.image_patch, config.d_model, image_tokens, config.dropout
        )
        self.audio_encoder = PatchEncoder(
            config.audio_patch, config.d_model, audio_tokens, config.dropout
        )
        self.image_to_audio = nn.MultiheadAttention(
            config.d_model, config.num_heads, config.dropout, batch_first=True
        )
        self.audio_to_image = nn.MultiheadAttention(
            config.d_model, config.num_heads, config.dropout, batch_first=True
        )
        self.image_norm = nn.LayerNorm(config.d_model)
        self.audio_norm = nn.LayerNorm(config.d_model)
        self.image_pool = AttentionPool(config.d_model)
        self.audio_pool = AttentionPool(config.d_model)
        self.joint_norm = nn.LayerNorm(config.d_model)
        self.classifier = nn.Sequential(
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_model, 10),
        )

    def forward_with_attention(
        self, image: torch.Tensor, audio: torch.Tensor
    ) -> CrossAttentionOutput:
        image_tokens = self.image_encoder(image)
        audio_tokens = self.audio_encoder(audio)
        image_context, image_attention = self.image_to_audio(
            query=image_tokens,
            key=audio_tokens,
            value=audio_tokens,
            need_weights=True,
            average_attn_weights=False,
        )
        audio_context, audio_attention = self.audio_to_image(
            query=audio_tokens,
            key=image_tokens,
            value=image_tokens,
            need_weights=True,
            average_attn_weights=False,
        )
        enhanced_image = self.image_norm(image_tokens + image_context)
        enhanced_audio = self.audio_norm(audio_tokens + audio_context)
        image_summary = self.image_pool(enhanced_image)
        audio_summary = self.audio_pool(enhanced_audio)
        joint = self.joint_norm(
            image_summary + audio_summary + image_summary * audio_summary
        )
        return CrossAttentionOutput(
            logits=self.classifier(joint),
            image_queries_audio=image_attention,
            audio_queries_image=audio_attention,
        )

    def forward(self, image: torch.Tensor, audio: torch.Tensor) -> torch.Tensor:
        return self.forward_with_attention(image, audio).logits


def build_model(name: ModelName, config: ModelConfig) -> nn.Module:
    if name == "image_only":
        return ImageOnlyClassifier(config)
    if name == "audio_only":
        return AudioOnlyClassifier(config)
    if name == "cross_attention":
        return CrossAttentionClassifier(config)
    raise ValueError(f"Unknown model: {name}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
