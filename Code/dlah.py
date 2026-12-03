
from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def symmetric_info_nce(
    first: Tensor,
    second: Tensor,
    temperature: float = 0.07,
) -> Tensor:
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("Paired representations must share shape [B,D].")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")

    first = F.normalize(first, dim=-1)
    second = F.normalize(second, dim=-1)
    logits = first @ second.transpose(0, 1) / temperature
    targets = torch.arange(first.shape[0], device=first.device)
    first_to_second = F.cross_entropy(logits, targets)
    second_to_first = F.cross_entropy(logits.transpose(0, 1), targets)
    return 0.5 * (first_to_second + second_to_first)


class DualLevelAlignmentLoss(nn.Module):

    def __init__(
        self,
        prompt_dim: int,
        hash_bits: int,
        hidden_dim: int | None = None,
        temperature: float = 0.07,
        global_weight: float = 1.0,
        local_weight: float = 1.0,
    ) -> None:
        super().__init__()
        hidden_dim = prompt_dim if hidden_dim is None else hidden_dim
        self.temperature = temperature
        self.global_weight = global_weight
        self.local_weight = local_weight
        self.prompt_projection = nn.Sequential(
            nn.Linear(prompt_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hash_bits),
            nn.Tanh(),
        )

    def forward(
        self,
        image_hash: Tensor,
        refined_text_hash: Tensor,
        prompt_features: Tensor,
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        if image_hash.shape != refined_text_hash.shape:
            raise ValueError("Image and refined-text hashes must share shape [B,K].")
        if image_hash.shape[0] != prompt_features.shape[0]:
            raise ValueError("All inputs must use the same batch size.")

        prompt_hash = self.prompt_projection(prompt_features)
        if prompt_hash.shape != image_hash.shape:
            raise ValueError("Projected prompt and image hashes must share shape [B,K].")

        global_loss = symmetric_info_nce(
            image_hash, refined_text_hash, self.temperature
        )
        local_loss = symmetric_info_nce(
            image_hash, prompt_hash, self.temperature
        )
        total = self.global_weight * global_loss + self.local_weight * local_loss
        details = {
            "global_loss": global_loss,
            "local_loss": local_loss,
            "prompt_hash": prompt_hash,
        }
        return total, details


if __name__ == "__main__":
    torch.manual_seed(7)
    criterion = DualLevelAlignmentLoss(prompt_dim=512, hash_bits=64)
    loss, parts = criterion(
        torch.randn(16, 64),
        torch.randn(16, 64),
        torch.randn(16, 512),
    )
    print(float(loss), float(parts["global_loss"]), float(parts["local_loss"]))