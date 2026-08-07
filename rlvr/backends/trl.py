import gc
from importlib import metadata
from typing import Any, Dict, List

import torch
from datasets import Dataset

from ..config import RunConfig
from ..rewards import combined_reward
from .base import BackendResult, TrainingBackend
from .registry import register_backend
from .utils import evaluate_checkpoint


def trl_combined_reward(
    prompts: List[str],
    completions: List[Any],
    answer: List[str],
    **kwargs,
) -> List[float]:
    """Adapt the project's reward function to TRL's callable contract."""
    del kwargs
    formatted = []
    for completion in completions:
        if isinstance(completion, str):
            formatted.append([{"content": completion}])
        elif isinstance(completion, list) and completion:
            formatted.append(completion)
        else:
            formatted.append([{"content": str(completion)}])
    return combined_reward(list(prompts), formatted, list(answer))


def _algorithm_options(algorithm: str) -> Dict[str, Any]:
    options = {
        "grpo": {
            "loss_type": "grpo",
            "scale_rewards": "group",
            "importance_sampling_level": "token",
        },
        "dr_grpo": {
            "loss_type": "dr_grpo",
            "scale_rewards": False,
            "importance_sampling_level": "token",
        },
        "gspo": {
            "loss_type": "grpo",
            "scale_rewards": "group",
            "importance_sampling_level": "sequence",
        },
    }
    return options[algorithm]


def _load_trl():
    try:
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as error:
        raise RuntimeError(
            "The TRL backend is optional. Install requirements-trl.txt first."
        ) from error

    fields = getattr(GRPOConfig, "__dataclass_fields__", {})
    required = {
        "loss_type",
        "scale_rewards",
        "importance_sampling_level",
        "use_vllm",
    }
    missing = required - set(fields)
    if missing:
        version = metadata.version("trl")
        raise RuntimeError(
            f"TRL {version} lacks required GRPOConfig fields: {sorted(missing)}. "
            "Install the version specified in requirements-trl.txt."
        )
    return GRPOConfig, GRPOTrainer


@register_backend("trl")
class TRLTrainingBackend(TrainingBackend):
    """Reference implementation powered by Hugging Face TRL."""

    name = "trl"

    def validate_environment(self, config: RunConfig) -> None:
        _load_trl()
        if config.trl.use_vllm:
            try:
                metadata.version("vllm")
            except metadata.PackageNotFoundError as error:
                raise RuntimeError(
                    "vLLM is enabled but not installed. Install "
                    "requirements-vllm.txt first."
                ) from error

    def run(
        self,
        config: RunConfig,
        train_data: List[Dict[str, str]],
        eval_data: List[Dict[str, str]],
    ) -> BackendResult:
        GRPOConfig, GRPOTrainer = _load_trl()
        initial_accuracy = evaluate_checkpoint(
            config.model_name,
            eval_data,
            config.seed,
            config.training.max_completion_length,
        )

        # TRL's effective batch counts generated sequences. B prompts with G
        # generations therefore correspond to B*G examples per optimizer step.
        per_device_batch = (
            config.training.batch_size * config.training.num_generations
        )
        args = GRPOConfig(
            output_dir=config.output_dir,
            max_steps=config.training.num_steps * config.training.num_iterations,
            per_device_train_batch_size=per_device_batch,
            num_generations=config.training.num_generations,
            max_completion_length=config.training.max_completion_length,
            learning_rate=config.training.learning_rate,
            beta=config.training.beta,
            epsilon=config.training.epsilon,
            num_iterations=1,
            temperature=1.0,
            gradient_checkpointing=True,
            bf16=True,
            logging_steps=1,
            save_strategy="no",
            report_to=config.trl.report_to,
            remove_unused_columns=False,
            seed=config.seed,
            model_init_kwargs={
                "dtype": "bfloat16",
                "attn_implementation": "flash_attention_2",
            },
            use_vllm=config.trl.use_vllm,
            vllm_mode=config.trl.vllm_mode,
            vllm_gpu_memory_utilization=(
                config.trl.vllm_gpu_memory_utilization
            ),
            **_algorithm_options(config.algorithm),
        )
        trainer = GRPOTrainer(
            model=config.model_name,
            args=args,
            reward_funcs=trl_combined_reward,
            train_dataset=Dataset.from_list(train_data),
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        train_output = trainer.train(
            resume_from_checkpoint=config.trl.resume_from_checkpoint
        )
        trainer.save_model(config.output_dir)
        metrics = {
            key: value
            for key, value in train_output.metrics.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        metrics["peak_gpu_memory_gb"] = (
            torch.cuda.max_memory_allocated() / 1024**3
            if torch.cuda.is_available()
            else 0.0
        )
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        final_accuracy = evaluate_checkpoint(
            config.output_dir,
            eval_data,
            config.seed,
            config.training.max_completion_length,
        )
        return BackendResult(
            backend=self.name,
            algorithm=config.algorithm,
            output_dir=config.output_dir,
            initial_accuracy=initial_accuracy,
            final_accuracy=final_accuracy,
            train_metrics=metrics,
        )
