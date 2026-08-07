from typing import Dict, List

from .data import extract_model_answer, extract_single_number


Completion = List[Dict[str, str]]


def correctness_reward(
    prompts: List[str], completions: List[Completion], answers: List[str]
) -> List[float]:
    """Reward exact answers with 2.0 and numerically equal answers with 1.5."""
    del prompts  # Kept in the interface so prompt-aware rewards can be plugged in.
    responses = [completion[0]["content"] for completion in completions]
    extracted = [extract_model_answer(response) for response in responses]
    rewards = []
    for predicted, expected in zip(extracted, answers):
        if predicted == expected:
            rewards.append(2.0)
            continue
        pred_num = extract_single_number(str(predicted))
        exp_num = extract_single_number(str(expected))
        rewards.append(
            1.5
            if pred_num is not None and exp_num is not None and pred_num == exp_num
            else 0.0
        )
    return rewards


def format_reward(completions: List[Completion]) -> List[float]:
    """Give 0.2 for each required reasoning/answer tag."""
    tags = ("<reasoning>", "</reasoning>", "<answer>", "</answer>")
    return [
        sum(0.2 for tag in tags if tag in completion[0]["content"])
        for completion in completions
    ]


def combined_reward(
    prompts: List[str], completions: List[Completion], answers: List[str]
) -> List[float]:
    correctness = correctness_reward(prompts, completions, answers)
    formatting = format_reward(completions)
    return [left + right for left, right in zip(correctness, formatting)]
