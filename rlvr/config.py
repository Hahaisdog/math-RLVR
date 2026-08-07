from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    num_iterations: int = 1
    num_steps: int = 200
    batch_size: int = 2
    num_generations: int = 8
    max_completion_length: int = 400
    beta: float = 0.04
    learning_rate: float = 5e-6
    epsilon: float = 0.1

    def as_kwargs(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    eval_size: int = 50
    seed: int = 42
    algorithms: tuple[str, ...] = ("gspo", "grpo", "dr_grpo")


@dataclass(frozen=True)
class TRLConfig:
    """Options owned by the TRL baseline and its rollout engine."""

    use_vllm: bool = False
    vllm_mode: str = "colocate"
    vllm_gpu_memory_utilization: float = 0.3
    report_to: str = "none"
    resume_from_checkpoint: bool = False


@dataclass(frozen=True)
class RunConfig:
    """Serializable configuration for one backend/algorithm experiment."""

    backend: str = "native"
    algorithm: str = "grpo"
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    output_dir: str = "outputs/native_grpo"
    log_dir: str = "logs"
    eval_size: int = 50
    seed: int = 42
    training: TrainingConfig = field(default_factory=TrainingConfig)
    trl: TRLConfig = field(default_factory=TRLConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "RunConfig":
        known = {
            "backend",
            "algorithm",
            "model_name",
            "output_dir",
            "log_dir",
            "eval_size",
            "seed",
            "training",
            "trl",
        }
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown run configuration keys: {sorted(unknown)}")
        data = dict(values)
        data["training"] = TrainingConfig(**data.get("training", {}))
        data["trl"] = TRLConfig(**data.get("trl", {}))
        config = cls(**data)
        config.validate()
        return config

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunConfig":
        with Path(path).open(encoding="utf-8") as handle:
            values = yaml.safe_load(handle) or {}
        if not isinstance(values, dict):
            raise ValueError("The top level of a run config must be a mapping")
        return cls.from_dict(values)

    def validate(self) -> None:
        if not self.backend or not self.algorithm:
            raise ValueError("backend and algorithm must not be empty")
        if self.trl.vllm_mode not in {"colocate", "server"}:
            raise ValueError("trl.vllm_mode must be 'colocate' or 'server'")
        if self.trl.use_vllm and self.backend != "trl":
            raise ValueError("vLLM rollout is managed by the TRL backend")
        if self.training.batch_size < 1 or self.training.num_generations < 2:
            raise ValueError("batch_size must be >= 1 and num_generations must be >= 2")
        if self.training.num_steps < 1 or self.eval_size < 1:
            raise ValueError("num_steps and eval_size must be positive")
