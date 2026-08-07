from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from ..config import RunConfig


@dataclass
class BackendResult:
    backend: str
    algorithm: str
    output_dir: str
    initial_accuracy: float
    final_accuracy: float
    train_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TrainingBackend(ABC):
    """A complete train/evaluate implementation for one experiment."""

    name = "base"

    def validate_environment(self, config: RunConfig) -> None:
        """Fail before loading data when optional runtime dependencies are absent."""
        del config

    @abstractmethod
    def run(
        self,
        config: RunConfig,
        train_data: List[Dict[str, str]],
        eval_data: List[Dict[str, str]],
    ) -> BackendResult:
        raise NotImplementedError
