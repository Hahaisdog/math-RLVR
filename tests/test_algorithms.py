import unittest

import torch

from rlvr.algorithms import available_algorithms, create_algorithm


class AlgorithmTests(unittest.TestCase):
    def test_builtin_algorithms_are_registered(self):
        self.assertEqual(
            available_algorithms(), ("dr_grpo", "grpo", "gspo")
        )

    def test_grpo_standardizes_each_prompt_group(self):
        rewards = torch.tensor([[0.0, 1.0, 3.0], [4.0, 4.0, 4.0]])
        advantages = create_algorithm("grpo").compute_advantages(rewards)
        self.assertAlmostEqual(advantages[:3].mean().item(), 0.0, places=6)
        self.assertAlmostEqual(advantages[:3].std(unbiased=False).item(), 1.0)
        torch.testing.assert_close(advantages[3:], torch.zeros(3))

    def test_dr_grpo_centers_rewards_without_std_scaling(self):
        rewards = torch.tensor([[0.0, 1.0, 3.0]])
        advantages = create_algorithm("dr_grpo").compute_advantages(rewards)
        expected = torch.tensor([-4 / 3, -1 / 3, 5 / 3])
        torch.testing.assert_close(advantages, expected)

    def test_dr_grpo_uses_fixed_generation_budget_for_reduction(self):
        objective = torch.ones((2, 4))
        mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 1]])

        reduced = create_algorithm("dr_grpo").reduce_objective(
            objective, mask, normalization_length=4
        )

        # (2 / 4 + 4 / 4) / 2. Unlike response-length averaging, the two
        # sequences contribute 0.5 and 1.0 respectively.
        self.assertAlmostEqual(reduced.item(), 0.75)

    def test_dr_grpo_requires_a_global_normalization_length(self):
        with self.assertRaisesRegex(ValueError, "normalization_length"):
            create_algorithm("dr_grpo").reduce_objective(
                torch.ones((1, 2)), torch.ones((1, 2))
            )

    def test_beta_zero_does_not_require_reference_log_probs(self):
        algorithm = create_algorithm("dr_grpo")
        log_probs = torch.zeros((2, 2), requires_grad=True)
        loss = algorithm.compute_loss(
            current_log_probs=log_probs,
            old_log_probs=torch.zeros_like(log_probs),
            ref_log_probs=None,
            completion_mask=torch.ones_like(log_probs),
            rewards=torch.tensor([[0.0, 1.0]]),
            beta=0.0,
            epsilon=0.1,
            normalization_length=2,
        )

        loss.backward()
        self.assertIsNotNone(log_probs.grad)

    def test_gspo_uses_one_ratio_per_sequence(self):
        current = torch.log(torch.tensor([[2.0, 8.0, 100.0], [1.0, 4.0, 1.0]]))
        old = torch.zeros_like(current)
        mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
        ratio = create_algorithm("gspo").compute_ratio(current, old, mask)
        torch.testing.assert_close(ratio[0], torch.full((3,), 4.0))
        expected_second = torch.tensor(4.0 ** (1 / 3))
        torch.testing.assert_close(ratio[1], expected_second.expand(3))


if __name__ == "__main__":
    unittest.main()
