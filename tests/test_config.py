import tempfile
import unittest
from pathlib import Path

from rlvr.cli import build_parser, resolve_config
from rlvr.config import RunConfig


class RunConfigTests(unittest.TestCase):
    def test_load_nested_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.yaml"
            path.write_text(
                "backend: trl\n"
                "algorithm: gspo\n"
                "training:\n"
                "  num_steps: 3\n"
                "  num_generations: 4\n"
                "trl:\n"
                "  use_vllm: true\n",
                encoding="utf-8",
            )
            config = RunConfig.from_yaml(path)
        self.assertEqual(config.backend, "trl")
        self.assertEqual(config.algorithm, "gspo")
        self.assertEqual(config.training.num_steps, 3)
        self.assertEqual(config.training.num_generations, 4)
        self.assertTrue(config.trl.use_vllm)

    def test_unknown_key_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            RunConfig.from_dict({"backed": "native"})

    def test_paper_dr_grpo_config_disables_reference_kl(self):
        config = RunConfig.from_yaml("configs/native_dr_grpo.yaml")

        self.assertEqual(config.algorithm, "dr_grpo")
        self.assertEqual(config.training.beta, 0.0)
        self.assertEqual(config.training.max_completion_length, 400)

    def test_smoke_config_keeps_enough_tokens_for_a_complete_answer(self):
        args = build_parser().parse_args(
            ["train", "--config", "configs/native_grpo.yaml", "--smoke"]
        )

        config = resolve_config(args)

        self.assertEqual(config.training.num_steps, 1)
        self.assertEqual(config.training.num_generations, 2)
        self.assertEqual(config.training.max_completion_length, 256)
