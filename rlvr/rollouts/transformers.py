from typing import Any, List

import torch

from ..checkpointing import enable_gradient_checkpointing
from .base import RolloutBackend, RolloutBatch


def create_completion_mask(
    completion_ids: torch.Tensor, eos_token_id: int
) -> torch.Tensor:
    is_eos = completion_ids == eos_token_id
    batch_size = is_eos.size(0)
    eos_index = torch.full(
        (batch_size,),
        completion_ids.size(1),
        dtype=torch.long,
        device=completion_ids.device,
    )
    has_eos = is_eos.any(dim=1)
    if has_eos.any():
        eos_index[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
    positions = torch.arange(
        completion_ids.size(1), device=completion_ids.device
    ).expand(batch_size, -1)
    return (positions <= eos_index.unsqueeze(1)).int()


class TransformersRolloutBackend(RolloutBackend):
    """Synchronous rollout through ``transformers.generate``."""

    name = "transformers"

    def generate(
        self,
        model: Any,
        tokenizer: Any,
        prompts: List[str],
        num_generations: int,
        max_completion_length: int,
        device: torch.device,
    ) -> RolloutBatch:
        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, padding_side="left"
        ).to(device)
        prompt_ids = inputs["input_ids"]
        prompt_mask = inputs["attention_mask"]
        prompt_length = prompt_ids.size(1)
        prompt_ids = prompt_ids.repeat_interleave(num_generations, dim=0)
        prompt_mask = prompt_mask.repeat_interleave(num_generations, dim=0)

        model.gradient_checkpointing_disable()
        try:
            outputs = model.generate(
                prompt_ids,
                attention_mask=prompt_mask,
                max_new_tokens=max_completion_length,
                do_sample=True,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                early_stopping=False,
                use_cache=True,
            )
        finally:
            enable_gradient_checkpointing(model)

        completion_ids = outputs[:, prompt_length:]
        completion_mask = create_completion_mask(
            completion_ids, tokenizer.eos_token_id
        )
        return RolloutBatch(
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            completion_ids=completion_ids,
            completion_mask=completion_mask,
        )
