import copy
import random
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from .algorithms import RLVRAlgorithm
from .checkpointing import enable_gradient_checkpointing
from .data import (
    SYSTEM_PROMPT,
    answers_match,
    build_prompt,
    extract_dataset_answer,
    extract_last_number,
    extract_model_answer,
    extract_single_number,
    load_gsm8k,
)
from .distributed import get_distributed_context
from .logging_utils import get_logger
from .rewards import Completion, combined_reward
from .rollouts import (
    RolloutBackend,
    TransformersRolloutBackend,
    create_completion_mask,
)


RewardFunction = Callable[[List[str], List[Completion], List[str]], List[float]]


class RLVRTrainer:
    """Common rollout, optimization, evaluation, and persistence machinery."""

    def __init__(
        self,
        model_name: str,
        output_dir: str,
        algorithm: Optional[RLVRAlgorithm] = None,
        reward_function: RewardFunction = combined_reward,
        rollout_backend: Optional[RolloutBackend] = None,
        seed: int = 42,
    ):
        self.distributed = get_distributed_context()
        self._set_random_seed(seed + self.distributed.rank)
        self.model_name = model_name
        self.output_dir = output_dir
        self.algorithm = algorithm
        self.reward_function = reward_function
        self.rollout_backend = rollout_backend or TransformersRolloutBackend()
        self.device = self.distributed.device
        self.model = None
        self.tokenizer = None
        self.ref_model = None
        get_logger().info("Initializing trainer with model: %s", model_name)

    @staticmethod
    def _unwrap_model(model):
        return model.module if isinstance(model, DistributedDataParallel) else model

    @staticmethod
    def _set_random_seed(seed: int = 42) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Compatibility helpers retained from the original single-file trainer.
    load_dataset = staticmethod(load_gsm8k)
    _build_prompt = staticmethod(build_prompt)
    _extract_answer_from_dataset = staticmethod(extract_dataset_answer)
    extract_answer_from_model_output = staticmethod(extract_model_answer)
    _extract_single_number = staticmethod(extract_single_number)
    _extract_last_number = staticmethod(extract_last_number)

    def setup_model(self):
        logger = get_logger()
        logger.info("Downloading model...")
        device_map = (
            {"": self.distributed.local_rank}
            if self.distributed.enabled
            else "auto"
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            attn_implementation="flash_attention_2",
            torch_dtype=torch.bfloat16,
            device_map=device_map,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, padding_side="left"
        )
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.config.eos_token_id = self.tokenizer.eos_token_id
        if self.distributed.enabled:
            self.model = DistributedDataParallel(
                self.model,
                device_ids=[self.distributed.local_rank],
                output_device=self.distributed.local_rank,
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
            )
        logger.info("Model loaded: %s", self.model_name)
        logger.info(
            "Using device: %s (rank %s/%s)",
            self.device,
            self.distributed.rank,
            self.distributed.world_size,
        )
        return self

    def optimize_memory(self):
        policy_model = self._unwrap_model(self.model)
        policy_model.train()
        policy_model.config.use_cache = False
        enable_gradient_checkpointing(policy_model)
        get_logger().info("Memory optimization applied")
        return self

    def evaluate(
        self, eval_data: List[Dict[str, str]], max_new_tokens: int = 400
    ) -> float:
        logger = get_logger()
        total = len(eval_data)
        if total == 0:
            return 0.0
        correct = 0
        policy_model = self._unwrap_model(self.model)
        policy_model.eval()
        logger.info("\n%s", "=" * 50)
        logger.info("EVALUATION ON %s EXAMPLES", total)
        logger.info("%s", "=" * 50)

        for index, example in enumerate(eval_data):
            prompt = example["prompt"]
            expected = example["answer"]
            inputs = self.tokenizer(
                prompt, return_tensors="pt", padding=True, padding_side="left"
            ).to(self.device)
            with torch.no_grad():
                outputs = policy_model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    num_return_sequences=1,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    forced_eos_token_id=self.tokenizer.eos_token_id,
                    early_stopping=False,
                    use_cache=True,
                )
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            predicted = extract_model_answer(response)
            is_correct = answers_match(predicted, expected)
            correct += int(is_correct)
            logger.info(
                "\nExample %s/%s | Correct: %s\nPrompt: %s\n\nExpected: %s\n\n"
                "Completion: %s\n\nExtracted: %s\n%s",
                index + 1,
                total,
                "✓" if is_correct else "✗",
                prompt,
                expected,
                response[len(prompt) :],
                predicted,
                "-" * 50,
            )

        accuracy = correct / total * 100
        logger.info("\nAccuracy: %.2f%% (%s/%s)", accuracy, correct, total)
        logger.info("%s", "=" * 50)
        policy_model.train()
        return accuracy

    @staticmethod
    def _compute_log_probs(
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits_to_keep: int,
    ) -> torch.Tensor:
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[
            :, :-1, :
        ]
        target_ids = input_ids[:, -logits_to_keep:]
        logits = logits[:, -logits_to_keep:, :]
        log_probs = nn.functional.log_softmax(logits, dim=-1)
        return log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)

    _create_completion_mask = staticmethod(create_completion_mask)

    def _generate_completions(
        self, prompts: List[str], num_generations: int, max_completion_length: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = self.rollout_backend.generate(
            model=self._unwrap_model(self.model),
            tokenizer=self.tokenizer,
            prompts=prompts,
            num_generations=num_generations,
            max_completion_length=max_completion_length,
            device=self.device,
        )
        return (
            batch.prompt_ids,
            batch.prompt_mask,
            batch.completion_ids,
            batch.completion_mask,
        )

    def _generate_rollout_data(
        self,
        batch_samples: List[Dict[str, str]],
        num_generations: int,
        max_completion_length: int,
    ) -> Dict[str, Any]:
        prompts = [sample["prompt"] for sample in batch_samples]
        answers = [sample["answer"] for sample in batch_samples]
        with torch.no_grad():
            prompt_ids, prompt_mask, completion_ids, completion_mask = (
                self._generate_completions(
                    prompts, num_generations, max_completion_length
                )
            )
            input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
            logits_to_keep = completion_ids.size(1)
            old_log_probs = self._compute_log_probs(
                self._unwrap_model(self.model),
                input_ids,
                attention_mask,
                logits_to_keep,
            )
            ref_log_probs = (
                self._compute_log_probs(
                    self.ref_model, input_ids, attention_mask, logits_to_keep
                )
                if self.ref_model is not None
                else None
            )

        completions = [
            [{"content": self.tokenizer.decode(ids, skip_special_tokens=True)}]
            for ids in completion_ids
        ]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "completion_mask": completion_mask,
            "old_log_probs": old_log_probs,
            "ref_log_probs": ref_log_probs,
            "completions": completions,
            "prompts": [prompt for prompt in prompts for _ in range(num_generations)],
            "answers": [answer for answer in answers for _ in range(num_generations)],
            "logits_to_keep": logits_to_keep,
            "batch_size": len(prompts),
            "num_generations": num_generations,
            "normalization_length": max_completion_length,
        }

    def _compute_loss(
        self, rollout_data: Dict[str, Any], beta: float, epsilon: float
    ) -> Tuple[torch.Tensor, float]:
        if self.algorithm is None:
            raise ValueError("An algorithm is required for training")
        current_log_probs = self._compute_log_probs(
            self.model,
            rollout_data["input_ids"],
            rollout_data["attention_mask"],
            rollout_data["logits_to_keep"],
        )
        rewards = torch.tensor(
            self.reward_function(
                rollout_data["prompts"],
                rollout_data["completions"],
                rollout_data["answers"],
            ),
            dtype=torch.float32,
            device=self.device,
        ).view(rollout_data["batch_size"], rollout_data["num_generations"])
        average_reward = self.distributed.mean_float(rewards.mean().item())
        get_logger().info("Average Reward: %.6f", average_reward)
        loss = self.algorithm.compute_loss(
            current_log_probs=current_log_probs,
            old_log_probs=rollout_data["old_log_probs"],
            ref_log_probs=rollout_data["ref_log_probs"],
            completion_mask=rollout_data["completion_mask"],
            rewards=rewards,
            beta=beta,
            epsilon=epsilon,
            normalization_length=rollout_data["normalization_length"],
        )
        return loss, average_reward

    def train(
        self,
        train_data: List[Dict[str, str]],
        num_iterations: int,
        num_steps: int,
        batch_size: int,
        num_generations: int,
        max_completion_length: int,
        beta: float,
        learning_rate: float,
        epsilon: float,
    ) -> None:
        if self.algorithm is None:
            raise ValueError("Pass an RLVRAlgorithm to RLVRTrainer before training")
        logger = get_logger()
        logger.info("\nStarting RL training with %s...", self.algorithm.name.upper())

        for iteration in range(num_iterations):
            logger.info("\n%s", "=" * 50)
            logger.info("ITERATION %s/%s", iteration + 1, num_iterations)
            logger.info("%s", "=" * 50)
            if beta != 0:
                self.ref_model = copy.deepcopy(self._unwrap_model(self.model))
                self.ref_model.eval()
                for parameter in self.ref_model.parameters():
                    parameter.requires_grad = False
            else:
                # The Dr.GRPO paper assumes beta=0, so no reference policy is
                # needed for its paper-faithful training recipe.
                self.ref_model = None
                logger.info("beta=0: skipping reference model and KL computation")

            optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate)
            self.model.train()
            for step in range(num_steps):
                batch_samples = random.sample(train_data, batch_size)
                rollout_data = self._generate_rollout_data(
                    batch_samples, num_generations, max_completion_length
                )
                loss, average_reward = self._compute_loss(
                    rollout_data, beta=beta, epsilon=epsilon
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.1)
                optimizer.step()
                logger.info(
                    "Iter: %s/%s, Step: %s/%s, Loss: %.6f, Avg Reward: %.6f, "
                    "Algorithm: %s",
                    iteration + 1,
                    num_iterations,
                    step + 1,
                    num_steps,
                    loss.item(),
                    average_reward,
                    self.algorithm.name.upper(),
                )

        if self.distributed.is_main:
            logger.info("\nSaving fine-tuned model...")
            self._unwrap_model(self.model).save_pretrained(self.output_dir)
            self.tokenizer.save_pretrained(self.output_dir)
            logger.info("Model saved to %s", self.output_dir)
        self.distributed.barrier()

    def test_model(self, prompts: List[str], max_new_tokens: int = 400) -> None:
        logger = get_logger()
        policy_model = self._unwrap_model(self.model)
        policy_model.eval()
        logger.info("\n%s\nMODEL TESTING\n%s", "=" * 50, "=" * 50)
        for index, prompt in enumerate(prompts):
            full_prompt = build_prompt(
                [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ]
            )
            inputs = self.tokenizer(
                full_prompt, return_tensors="pt", padding=True, padding_side="left"
            ).to(self.device)
            with torch.no_grad():
                outputs = policy_model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=0.7,
                    num_return_sequences=1,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    do_sample=True,
                    early_stopping=False,
                    use_cache=True,
                )
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            logger.info(
                "Test #%s | Prompt: %s\n\nFull completion: %s\n\nExtracted: %s\n%s",
                index + 1,
                prompt,
                response[len(full_prompt) :],
                extract_model_answer(response),
                "-" * 50,
            )
        policy_model.train()
