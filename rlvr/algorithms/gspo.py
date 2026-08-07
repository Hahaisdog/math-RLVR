import torch

from .grpo import GRPO
from .registry import register_algorithm


@register_algorithm("gspo")
class GSPO(GRPO):
    """GSPO: one length-normalized importance ratio for each sequence."""

    name = "gspo"

    def compute_ratio(
        self,
        current_log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        completion_mask: torch.Tensor,
    ) -> torch.Tensor:
        log_ratio = current_log_probs - old_log_probs
        sequence_lengths = completion_mask.sum(dim=1).clamp(min=1)
        sequence_ratio = torch.exp(
            (log_ratio * completion_mask).sum(dim=1) / sequence_lengths
        )
        return sequence_ratio.unsqueeze(1).expand_as(current_log_probs)
