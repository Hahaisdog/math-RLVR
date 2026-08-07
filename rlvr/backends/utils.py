import gc

import torch

from ..trainer import RLVRTrainer


def release_native_trainer(trainer: RLVRTrainer) -> None:
    trainer.model = None
    trainer.ref_model = None
    trainer.tokenizer = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_checkpoint(
    model_name: str, eval_data, seed: int, max_new_tokens: int
) -> float:
    evaluator = RLVRTrainer(
        model_name=model_name,
        output_dir="unused_eval_output",
        seed=seed,
    ).setup_model()
    try:
        return evaluator.evaluate(eval_data, max_new_tokens=max_new_tokens)
    finally:
        release_native_trainer(evaluator)
