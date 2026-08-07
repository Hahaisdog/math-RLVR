import torch

from .base import RLVRAlgorithm
from .registry import register_algorithm


@register_algorithm("grpo")
class GRPO(RLVRAlgorithm):
    """GRPO: token-level ratios and group-standardized advantages."""

    name = "grpo"

    def compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        means = rewards.mean(dim=1, keepdim=True)
        stds = rewards.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-4)
        return ((rewards - means) / stds).reshape(-1)
