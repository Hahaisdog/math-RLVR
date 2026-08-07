import unittest

from rlvr.backends import available_backends
from rlvr.backends.trl import _algorithm_options, trl_combined_reward


class BackendTests(unittest.TestCase):
    def test_backends_register_without_optional_trl_install(self):
        self.assertEqual(available_backends(), ("native", "trl"))

    def test_trl_algorithm_mapping(self):
        self.assertEqual(_algorithm_options("grpo")["loss_type"], "grpo")
        self.assertFalse(_algorithm_options("dr_grpo")["scale_rewards"])
        self.assertEqual(
            _algorithm_options("gspo")["importance_sampling_level"], "sequence"
        )

    def test_trl_reward_adapter_accepts_plain_completions(self):
        rewards = trl_combined_reward(
            prompts=["question"],
            completions=["<reasoning>x</reasoning><answer>2</answer>"],
            answer=["2"],
        )
        self.assertAlmostEqual(rewards[0], 2.8)
