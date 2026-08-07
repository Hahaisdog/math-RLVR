from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, List

import torch


@dataclass
class RolloutBatch:
    prompt_ids: torch.Tensor
    prompt_mask: torch.Tensor
    completion_ids: torch.Tensor
    completion_mask: torch.Tensor


class RolloutBackend(ABC):
    """Generation interface used by the native trainer."""

    name = "base"

    @abstractmethod
    def generate(
        self,
        model: Any,
        tokenizer: Any,
        prompts: List[str],
        num_generations: int,
        max_completion_length: int,
        device: torch.device,
    ) -> RolloutBatch:
        raise NotImplementedError
