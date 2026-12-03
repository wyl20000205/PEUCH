
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def select_visual_concepts(
    image_features: Tensor,
    candidate_features: Tensor,
    top_k: int,
    threshold: float,
    candidate_mask: Optional[Tensor] = None,
    candidate_ids: Optional[Tensor] = None,
) -> Dict[str, Tensor]:
    if image_features.ndim != 2 or candidate_features.ndim != 3:
        raise ValueError("Expected image [B,D] and candidate [B,C,D] tensors.")
    if image_features.shape[0] != candidate_features.shape[0]:
        raise ValueError("Image and candidate batch sizes must match.")
    if image_features.shape[-1] != candidate_features.shape[-1]:
        raise ValueError("Image and candidate embedding dimensions must match.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")

    batch_size, candidate_count, _ = candidate_features.shape
    if candidate_count == 0:
        raise ValueError("At least one candidate concept is required.")

    if candidate_mask is None:
        candidate_mask = torch.ones(
            batch_size,
            candidate_count,
            dtype=torch.bool,
            device=candidate_features.device,
        )
    else:
        candidate_mask = candidate_mask.to(dtype=torch.bool)
        if candidate_mask.shape != (batch_size, candidate_count):
            raise ValueError("candidate_mask must have shape [B,C].")
    if not candidate_mask.any(dim=1).all():
        raise ValueError("Every sample must contain at least one valid candidate.")

    image_norm = F.normalize(image_features, dim=-1)
    candidate_norm = F.normalize(candidate_features, dim=-1)
    scores = torch.einsum("bd,bcd->bc", image_norm, candidate_norm)
    masked_scores = scores.masked_fill(~candidate_mask, float("-inf"))

    retained_count = min(top_k, candidate_count)
    top_scores, top_indices = masked_scores.topk(retained_count, dim=1)
    selected_mask = top_scores.ge(threshold) & torch.isfinite(top_scores)

    missing = ~selected_mask.any(dim=1)
    if missing.any():
        selected_mask[missing, 0] = True

    if candidate_ids is None:
        candidate_ids = torch.arange(
            candidate_count, device=candidate_features.device
        ).expand(batch_size, -1)
    if candidate_ids.shape != (batch_size, candidate_count):
        raise ValueError("candidate_ids must have shape [B,C].")
    selected_ids = candidate_ids.gather(1, top_indices)

    return {
        "indices": top_indices,
        "concept_ids": selected_ids,
        "scores": top_scores,
        "mask": selected_mask,
        "all_scores": scores,
    }


class PromptGuidedTextRefinement(nn.Module):
    """Adaptively combine raw text and prompt features.

    The implementation follows
    ``alpha = sigmoid(W_r [f_y; f_p])`` and
    ``f_pt = alpha * f_p + (1-alpha) * f_y``.
    """

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        if embedding_dim < 1:
            raise ValueError("embedding_dim must be positive.")
        self.embedding_dim = embedding_dim
        self.gate = nn.Linear(2 * embedding_dim, embedding_dim)

    def forward(self, text_features: Tensor, prompt_features: Tensor) -> Dict[str, Tensor]:
        if text_features.shape != prompt_features.shape:
            raise ValueError("Text and prompt features must have identical shapes.")
        if text_features.ndim != 2 or text_features.shape[-1] != self.embedding_dim:
            raise ValueError("Expected text and prompt features with shape [B,D].")

        alpha = torch.sigmoid(
            self.gate(torch.cat((text_features, prompt_features), dim=-1))
        )
        refined = alpha * prompt_features + (1.0 - alpha) * text_features
        return {"refined_text": refined, "gate": alpha}


if __name__ == "__main__":
    torch.manual_seed(7)
    batch, candidates, dim = 4, 12, 512
    images = torch.randn(batch, dim)
    concepts = torch.randn(batch, candidates, dim)
    selection = select_visual_concepts(images, concepts, top_k=5, threshold=0.3)

    module = PromptGuidedTextRefinement(dim)
    output = module(torch.randn(batch, dim), torch.randn(batch, dim))
    print(selection["indices"].shape, output["refined_text"].shape)