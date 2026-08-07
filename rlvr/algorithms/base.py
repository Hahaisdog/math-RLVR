from abc import ABC
from typing import Optional

import torch


class RLVRAlgorithm(ABC):
    """Algorithm strategy used by the common RLVR training loop.

    Subclasses normally override ``compute_ratio`` and/or
    ``compute_advantages``. ``reduce_objective`` is another extension point for
    algorithms that use a different token/sequence normalization.
    """

    name = "base"

    def compute_ratio(
        self,
        current_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        completion_mask: torch.Tensor,
    ) -> torch.Tensor:
        del completion_mask
        return torch.exp(current_log_probs - old_log_probs)

    def compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def reduce_objective(
        self,
        per_token_objective: torch.Tensor,
        completion_mask: torch.Tensor,
        normalization_length: Optional[int] = None,
    ) -> torch.Tensor:
        """Match the original script: average tokens per sequence, then the batch."""
        del normalization_length
        token_counts = completion_mask.sum(dim=1).clamp(min=1)
        return ((per_token_objective * completion_mask).sum(dim=1) / token_counts).mean()

    def compute_loss(
        self,
        current_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        ref_log_probs: Optional[torch.Tensor],
        completion_mask: torch.Tensor,
        rewards: torch.Tensor,
        beta: float,
        epsilon: float,
        normalization_length: Optional[int] = None,
    ) -> torch.Tensor:
        ratio = self.compute_ratio(
            current_log_probs, old_log_probs, completion_mask
        )
        advantages = self.compute_advantages(rewards).unsqueeze(1)
        unclipped = ratio * advantages
        clipped = torch.clamp(ratio, 1 - epsilon, 1 + epsilon) * advantages
        surrogate = torch.min(unclipped, clipped)

        objective = surrogate
        if beta != 0:
            if ref_log_probs is None:
                raise ValueError("ref_log_probs are required when beta is non-zero")
            log_ratio_to_ref = ref_log_probs - current_log_probs
            kl = torch.exp(log_ratio_to_ref) - log_ratio_to_ref - 1
            objective = objective - beta * kl
        return -self.reduce_objective(
            objective,
            completion_mask,
            normalization_length=normalization_length,
        )
