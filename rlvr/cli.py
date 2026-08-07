import argparse
import json
from dataclasses import replace

from .algorithms import available_algorithms
from .backends import available_backends
from .config import RunConfig
from .distributed import cleanup_distributed, initialize_distributed
from .logging_utils import setup_logging
from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run modular RLVR experiments")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="train one backend/algorithm pair")
    train.add_argument("--config", help="YAML run configuration")
    train.add_argument("--backend", choices=available_backends())
    train.add_argument("--algorithm", choices=available_algorithms())
    train.add_argument("--output-dir")
    train.add_argument("--use-vllm", action="store_true")
    train.add_argument("--smoke", action="store_true", help="one tiny training step")

    subparsers.add_parser("list", help="list registered algorithms and backends")
    return parser


def resolve_config(args: argparse.Namespace) -> RunConfig:
    config = RunConfig.from_yaml(args.config) if args.config else RunConfig()
    if args.backend:
        config = replace(config, backend=args.backend)
    if args.algorithm:
        config = replace(config, algorithm=args.algorithm)
    if args.output_dir:
        config = replace(config, output_dir=args.output_dir)
    if args.use_vllm:
        config = replace(config, trl=replace(config.trl, use_vllm=True))
    if args.smoke:
        training = replace(
            config.training,
            num_iterations=1,
            num_steps=1,
            batch_size=1,
            num_generations=2,
            max_completion_length=256,
        )
        config = replace(config, training=training, eval_size=5)
    config.validate()
    return config


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "list":
        print("backends:", ", ".join(available_backends()))
        print("algorithms:", ", ".join(available_algorithms()))
        return 0

    config = resolve_config(args)
    distributed = initialize_distributed()
    if distributed.enabled and config.backend != "native":
        cleanup_distributed()
        raise ValueError("torchrun multi-GPU mode currently supports backend=native")
    setup_logging(config.log_dir, rank=distributed.rank)
    try:
        result = run_pipeline(config)
        if distributed.is_main:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    finally:
        cleanup_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
