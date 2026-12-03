from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn


def concept_ids_to_multihot(
    concept_ids: Tensor,
    vocabulary_size: int,
    selected_mask: Optional[Tensor] = None,
) -> Tensor:
    if concept_ids.ndim != 2:
        raise ValueError("concept_ids must have shape [B,K].")
    if vocabulary_size < 1:
        raise ValueError("vocabulary_size must be positive.")
    if selected_mask is None:
        selected_mask = torch.ones_like(concept_ids, dtype=torch.bool)
    if selected_mask.shape != concept_ids.shape:
        raise ValueError("selected_mask must match concept_ids.")
    if selected_mask.any():
        valid_ids = concept_ids[selected_mask]
        if valid_ids.min() < 0 or valid_ids.max() >= vocabulary_size:
            raise ValueError("A selected concept identifier is outside the vocabulary.")

    output = torch.zeros(
        concept_ids.shape[0],
        vocabulary_size,
        device=concept_ids.device,
        dtype=torch.float32,
    )
    safe_ids = concept_ids.clamp(min=0, max=vocabulary_size - 1)
    output.scatter_add_(1, safe_ids, selected_mask.to(output.dtype))
    return output.clamp_max_(1.0)


def jaccard_prior(pseudo_labels: Tensor, eps: float = 1e-8) -> Tensor:
    """Construct the batchwise pseudo-class prior matrix S."""
    if pseudo_labels.ndim != 2:
        raise ValueError("pseudo_labels must have shape [B,C].")
    labels = pseudo_labels.to(dtype=torch.float32).clamp(0.0, 1.0)
    intersection = labels @ labels.transpose(0, 1)
    cardinality = labels.sum(dim=1, keepdim=True)
    union = cardinality + cardinality.transpose(0, 1) - intersection
    prior = intersection / union.clamp_min(eps)
    prior.fill_diagonal_(1.0)
    return prior


def cross_modal_hash_affinity(image_hash: Tensor, text_hash: Tensor) -> Tensor:
    """Compute S_h = 0.5 * (h_x h_pt^T / K + 1)."""
    if image_hash.shape != text_hash.shape or image_hash.ndim != 2:
        raise ValueError("Image and text hashes must share shape [B,K].")
    bits = image_hash.shape[-1]
    return 0.5 * ((image_hash @ text_hash.transpose(0, 1)) / bits + 1.0)


class PseudoClassWiseHashLoss(nn.Module):
    """Match cross-modal hash affinity to the pseudo-class prior."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError("reduction must be mean, sum, or none.")
        self.reduction = reduction

    def forward(
        self,
        image_hash: Tensor,
        text_hash: Tensor,
        pseudo_class_prior: Tensor,
    ) -> Tensor:
        affinity = cross_modal_hash_affinity(image_hash, text_hash)
        if pseudo_class_prior.shape != affinity.shape:
            raise ValueError("pseudo_class_prior must have shape [B,B].")
        squared_error = (affinity - pseudo_class_prior) ** 2
        if self.reduction == "mean":
            return squared_error.mean()
        if self.reduction == "sum":
            return squared_error.sum()
        return squared_error


def binarize(continuous_hash: Tensor) -> Tensor:
    return torch.where(
        continuous_hash >= 0,
        torch.ones_like(continuous_hash),
        -torch.ones_like(continuous_hash),
    )


def hamming_distance(first_code: Tensor, second_code: Tensor) -> Tensor:
    if first_code.ndim != 2 or second_code.ndim != 2:
        raise ValueError("Codes must have shape [N,K] and [M,K].")
    if first_code.shape[-1] != second_code.shape[-1]:
        raise ValueError("Code lengths must match.")
    bits = first_code.shape[-1]
    return 0.5 * (bits - first_code @ second_code.transpose(0, 1))


def quantization_error(continuous_hash: Tensor) -> Tensor:
    """Mean squared distance between continuous representations and codes."""
    binary_code = binarize(continuous_hash)
    return (continuous_hash - binary_code).pow(2).mean()


if __name__ == "__main__":
    torch.manual_seed(7)
    ids = torch.tensor([[1, 4, 8], [1, 5, 8], [2, 3, 7]])
    labels = concept_ids_to_multihot(ids, vocabulary_size=10)
    prior = jaccard_prior(labels)
    criterion = PseudoClassWiseHashLoss()
    loss = criterion(torch.tanh(torch.randn(3, 64)), torch.tanh(torch.randn(3, 64)), prior)
    print(prior, float(loss))