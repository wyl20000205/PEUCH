
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn


class GroupwiseGRN(nn.Module):

    def __init__(
        self,
        feature_dim: int,
        groups: int = 16,
        coefficient: float = 0.1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if feature_dim < 1 or groups < 1 or feature_dim % groups != 0:
            raise ValueError("feature_dim must be positive and divisible by groups.")
        self.feature_dim = feature_dim
        self.groups = groups
        self.group_width = feature_dim // groups
        self.eps = eps
        self.register_buffer(
            "coefficient", torch.tensor(float(coefficient)), persistent=True
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.shape[-1] != self.feature_dim:
            raise ValueError("The final feature dimension is incorrect.")
        grouped = features.reshape(*features.shape[:-1], self.groups, self.group_width)
        response = grouped.norm(p=2, dim=-1, keepdim=True)
        normalized = response / (response.mean(dim=-2, keepdim=True) + self.eps)
        output = grouped + self.coefficient * grouped * normalized
        return output.reshape_as(features)


class LightweightSSM(nn.Module):
    """A compact state-space-inspired sequence filter with a stable interface."""

    def __init__(self, feature_dim: int, expansion: int = 2, conv_width: int = 4) -> None:
        super().__init__()
        hidden_dim = feature_dim * expansion
        self.norm = nn.LayerNorm(feature_dim)
        self.input_projection = nn.Linear(feature_dim, 2 * hidden_dim)
        self.depthwise_conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=conv_width,
            padding=conv_width - 1,
            groups=hidden_dim,
        )
        self.output_projection = nn.Linear(hidden_dim, feature_dim)

    def forward(self, sequence: Tensor) -> Tensor:
        if sequence.ndim != 3:
            raise ValueError("The SSM input must have shape [B,L,D].")
        residual = sequence
        value, gate = self.input_projection(self.norm(sequence)).chunk(2, dim=-1)
        filtered = self.depthwise_conv(value.transpose(1, 2))
        filtered = filtered[..., : sequence.shape[1]].transpose(1, 2)

        steps = torch.arange(
            1,
            sequence.shape[1] + 1,
            device=sequence.device,
            dtype=sequence.dtype,
        ).view(1, -1, 1)
        state = torch.cumsum(torch.tanh(filtered), dim=1) / steps
        output = self.output_projection(state * torch.sigmoid(gate))
        return residual + output


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, output_dim),
    )


class SelectiveCrossModalFusion(nn.Module):
    """Fuse image and prompt-enhanced text features into continuous hash codes."""

    def __init__(
        self,
        feature_dim: int = 512,
        hash_bits: int = 64,
        groups: int = 16,
        grn_coefficient: float = 0.1,
        theta: float = 0.5,
        temperature: float = 0.5,
        flip_axes: Sequence[Tuple[int, ...]] = ((1,), (2,), (1, 2)),
        ssm: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive.")
        self.feature_dim = feature_dim
        self.hash_bits = hash_bits
        self.flip_axes = tuple(tuple(axis) for axis in flip_axes)

        self.grn = GroupwiseGRN(
            feature_dim, groups=groups, coefficient=grn_coefficient
        )
        self.calibration = _mlp(feature_dim, 2 * feature_dim, feature_dim)
        self.ssm = ssm if ssm is not None else LightweightSSM(feature_dim)
        self.post_ssm = _mlp(feature_dim, 2 * feature_dim, feature_dim)
        self.image_hash_head = nn.Linear(feature_dim, hash_bits)
        self.text_hash_head = nn.Linear(feature_dim, hash_bits)

        fixed_gate = torch.sigmoid(torch.tensor(float(theta / temperature)))
        self.register_buffer("fixed_gate", fixed_gate, persistent=True)

    def _calibrate(self, features: Tensor) -> Tensor:
        return self.calibration(self.grn(features))

    def _multi_axis_filter(self, feature_map: Tensor) -> Tensor:
        filtered_outputs = []
        for axes in self.flip_axes:
            flipped = torch.flip(feature_map, dims=axes)
            filtered = self.ssm(flipped)
            filtered_outputs.append(torch.flip(filtered, dims=axes))
        return torch.stack(filtered_outputs, dim=0).mean(dim=0)

    def forward(self, image_features: Tensor, refined_text_features: Tensor) -> Dict[str, Tensor]:
        if image_features.shape != refined_text_features.shape:
            raise ValueError("Image and text features must have identical shapes.")
        if image_features.ndim != 2 or image_features.shape[-1] != self.feature_dim:
            raise ValueError("Expected modality features with shape [B,D].")

        image_calibrated = self._calibrate(image_features)
        text_calibrated = self._calibrate(refined_text_features)
        feature_map = torch.stack((image_calibrated, text_calibrated), dim=1)

        filtered = self._multi_axis_filter(feature_map)
        fused = self.fixed_gate * filtered + (1.0 - self.fixed_gate) * feature_map
        refined = self.post_ssm(fused)
        image_branch, text_branch = refined[:, 0], refined[:, 1]

        image_hash = torch.tanh(self.image_hash_head(image_branch))
        text_hash = torch.tanh(self.text_hash_head(text_branch))
        return {
            "image_hash": image_hash,
            "text_hash": text_hash,
            "fused_map": fused,
            "fixed_gate": self.fixed_gate,
        }


if __name__ == "__main__":
    torch.manual_seed(7)
    module = SelectiveCrossModalFusion(feature_dim=512, hash_bits=64)
    result = module(torch.randn(8, 512), torch.randn(8, 512))
    print(result["image_hash"].shape, result["text_hash"].shape)