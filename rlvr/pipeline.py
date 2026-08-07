import json
import random
from pathlib import Path

from .backends import BackendResult, create_backend
from .config import RunConfig
from .data import load_gsm8k
from .distributed import get_distributed_context


def prepare_data(config: RunConfig):
    distributed = get_distributed_context()
    if distributed.enabled and not distributed.is_main:
        distributed.barrier()
    all_data = load_gsm8k("train")
    if distributed.enabled and distributed.is_main:
        distributed.barrier()
    random.Random(config.seed).shuffle(all_data)
    return all_data[config.eval_size :], all_data[: config.eval_size]


def run_pipeline(config: RunConfig) -> BackendResult:
    config.validate()
    backend = create_backend(config.backend)
    backend.validate_environment(config)
    train_data, eval_data = prepare_data(config)
    result = backend.run(config, train_data, eval_data)

    distributed = get_distributed_context()
    if distributed.is_main:
        output_dir = Path(config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "run_config.json").write_text(
            json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (output_dir / "metrics.json").write_text(
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return result
