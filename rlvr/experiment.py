import gc
import random
from typing import Dict

import torch

from .algorithms import create_algorithm
from .config import ExperimentConfig, TrainingConfig
from .data import load_gsm8k
from .logging_utils import get_logger, setup_logging
from .trainer import RLVRTrainer


TEST_PROMPTS = [
    "How much is 1+1?",
    "I have 3 apples, my friend eats one and I give 2 to my sister, "
    "how many apples do I have now?",
    "Solve the equation 6x + 4 = 40",
]


def release_trainer(trainer: RLVRTrainer) -> None:
    """Release complete model copies before starting the next experiment."""
    trainer.model = None
    trainer.ref_model = None
    trainer.tokenizer = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_experiments(
    experiment: ExperimentConfig = ExperimentConfig(),
    training: TrainingConfig = TrainingConfig(),
) -> Dict[str, Dict[str, float]]:
    logger = get_logger()
    all_data = load_gsm8k("train")
    random.Random(experiment.seed).shuffle(all_data)
    eval_data = all_data[: experiment.eval_size]
    train_data = all_data[experiment.eval_size :]

    baseline = RLVRTrainer(
        model_name=experiment.model_name,
        output_dir="raw_model",
        seed=experiment.seed,
    ).setup_model()
    logger.info("\nInitial evaluation for raw model %s ...", experiment.model_name)
    initial_accuracy = baseline.evaluate(eval_data)
    release_trainer(baseline)

    results = {}
    for algorithm_name in experiment.algorithms:
        algorithm = create_algorithm(algorithm_name)
        logger.info("\n%s", "=" * 70)
        logger.info("STARTING EXPERIMENT: %s", algorithm.name.upper())
        logger.info("%s", "=" * 70)
        trainer = RLVRTrainer(
            model_name=experiment.model_name,
            output_dir=f"finetuned_model_{algorithm.name}",
            algorithm=algorithm,
            seed=experiment.seed,
        ).setup_model()
        trainer.optimize_memory()
        trainer.train(train_data, **training.as_kwargs())
        final_accuracy = trainer.evaluate(eval_data)
        results[algorithm.name] = {
            "initial_accuracy": initial_accuracy,
            "final_accuracy": final_accuracy,
        }
        trainer.test_model(TEST_PROMPTS)
        release_trainer(trainer)

    logger.info(
        "%s EXPERIMENT COMPARISON RESULTS %s\n%s\n\nExperiment completed!",
        "=" * 20,
        "=" * 20,
        "\n".join(
            f"{name}: Init {metrics['initial_accuracy']:.2f}% → "
            f"Final {metrics['final_accuracy']:.2f}% "
            f"(Δ {metrics['final_accuracy'] - metrics['initial_accuracy']:.2f}%)"
            for name, metrics in results.items()
        ),
    )
    return results


def main() -> None:
    setup_logging("./logs/")
    run_experiments()


if __name__ == "__main__":
    main()
