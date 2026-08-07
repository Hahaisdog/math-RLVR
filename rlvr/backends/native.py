import time
from typing import Dict, List

import torch

from ..algorithms import create_algorithm
from ..config import RunConfig
from ..distributed import get_distributed_context
from ..rollouts import TransformersRolloutBackend
from ..trainer import RLVRTrainer
from .base import BackendResult, TrainingBackend
from .registry import register_backend
from .utils import release_native_trainer


@register_backend("native")
class NativeTrainingBackend(TrainingBackend):
    """The project's from-scratch PyTorch implementation."""

    name = "native"

    def run(
        self,
        config: RunConfig,
        train_data: List[Dict[str, str]],
        eval_data: List[Dict[str, str]],
    ) -> BackendResult:
        distributed = get_distributed_context()
        local_train_data = distributed.shard(train_data)
        trainer = RLVRTrainer(
            model_name=config.model_name,
            output_dir=config.output_dir,
            algorithm=create_algorithm(config.algorithm),
            rollout_backend=TransformersRolloutBackend(),
            seed=config.seed,
        ).setup_model()
        try:
            initial_accuracy = distributed.broadcast_float(
                trainer.evaluate(
                    eval_data,
                    max_new_tokens=config.training.max_completion_length,
                )
                if distributed.is_main
                else 0.0
            )
            trainer.optimize_memory()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            started_at = time.perf_counter()
            trainer.train(local_train_data, **config.training.as_kwargs())
            train_runtime = distributed.max_float(time.perf_counter() - started_at)
            local_peak_memory = (
                torch.cuda.max_memory_allocated() / 1024**3
                if torch.cuda.is_available()
                else 0.0
            )
            peak_memory = distributed.max_float(local_peak_memory)
            final_accuracy = distributed.broadcast_float(
                trainer.evaluate(
                    eval_data,
                    max_new_tokens=config.training.max_completion_length,
                )
                if distributed.is_main
                else 0.0
            )
        finally:
            release_native_trainer(trainer)

        return BackendResult(
            backend=self.name,
            algorithm=config.algorithm,
            output_dir=config.output_dir,
            initial_accuracy=initial_accuracy,
            final_accuracy=final_accuracy,
            train_metrics={
                "train_runtime_seconds": train_runtime,
                "peak_gpu_memory_gb": peak_memory,
                "world_size": distributed.world_size,
                "per_device_batch_size": config.training.batch_size,
                "global_batch_size": (
                    config.training.batch_size * distributed.world_size
                ),
                "global_generations_per_step": (
                    config.training.batch_size
                    * config.training.num_generations
                    * distributed.world_size
                ),
            },
        )
