import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from rlvr.rollouts import TransformersRolloutBackend, create_completion_mask
from rlvr.trainer import RLVRTrainer


class _TokenBatch(dict):
    def to(self, device):
        return self


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, prompts, **kwargs):
        return _TokenBatch(
            input_ids=torch.tensor([[5, 6]]),
            attention_mask=torch.tensor([[1, 1]]),
        )


class RolloutTests(unittest.TestCase):
    def test_completion_mask_stops_after_first_eos(self):
        completion_ids = torch.tensor([[4, 2, 8, 8], [4, 5, 6, 7]])
        mask = create_completion_mask(completion_ids, eos_token_id=2)
        torch.testing.assert_close(
            mask, torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.int32)
        )

    def test_memory_optimization_uses_non_reentrant_checkpointing(self):
        trainer = object.__new__(RLVRTrainer)
        trainer.model = Mock()
        trainer.model.config = SimpleNamespace(use_cache=True)

        trainer.optimize_memory()

        self.assertFalse(trainer.model.config.use_cache)
        trainer.model.gradient_checkpointing_enable.assert_called_once_with(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    def test_generation_restores_non_reentrant_checkpointing(self):
        model = Mock()
        model.generate.return_value = torch.tensor(
            [[5, 6, 7, 2], [5, 6, 8, 2]]
        )

        TransformersRolloutBackend().generate(
            model=model,
            tokenizer=_Tokenizer(),
            prompts=["question"],
            num_generations=2,
            max_completion_length=2,
            device=torch.device("cpu"),
        )

        model.gradient_checkpointing_disable.assert_called_once_with()
        model.gradient_checkpointing_enable.assert_called_once_with(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
