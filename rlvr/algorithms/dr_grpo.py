import torch

from .base import RLVRAlgorithm
from .registry import register_algorithm


@register_algorithm("dr_grpo")
class DrGRPO(RLVRAlgorithm):
    """Paper-faithful Dr.GRPO advantage and fixed-budget loss reduction."""

    name = "dr_grpo"

    def compute_advantages(self, rewards: torch.Tensor) -> torch.Tensor:
        return (rewards - rewards.mean(dim=1, keepdim=True)).reshape(-1)

    def reduce_objective(
        self,
        per_token_objective: torch.Tensor,
        completion_mask: torch.Tensor,
        normalization_length: int | None = None,
    ) -> torch.Tensor:
        """Normalize every response by one global generation budget.

        Dr.GRPO removes the response-dependent ``1 / |o_i|`` factor. The
        generation budget is therefore passed explicitly instead of inferred
        from the padded tensor width, which may vary between rollout batches.
        """
        if normalization_length is None or normalization_length < 1:
            raise ValueError(
                "DrGRPO requires a positive fixed normalization_length"
            )
        per_sequence = (per_token_objective * completion_mask).sum(dim=1)
        return (per_sequence / normalization_length).mean()
