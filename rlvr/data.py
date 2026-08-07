import re
from typing import Dict, List, Optional

from datasets import load_dataset

from .logging_utils import get_logger


SYSTEM_PROMPT = (
    "Respond in the following format:\n"
    "<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>"
)


def build_prompt(messages: List[Dict[str, str]]) -> str:
    return "\n".join(message["content"].strip() for message in messages)


def extract_dataset_answer(text: str) -> Optional[str]:
    if "####" not in text:
        return None
    return text.split("####", 1)[1].strip()


def extract_model_answer(text: str) -> Optional[str]:
    """Extract the value from the last complete answer tag."""
    parts = text.split("<answer>")
    if len(parts) < 2 or "</answer>" not in parts[-1]:
        return None
    answer = parts[-1].split("</answer>", 1)[0].strip()
    return None if answer == "..." else answer


def extract_last_number(text: str) -> Optional[float]:
    text = text.replace("$", "").replace("%", "")
    match = re.search(r"(?:^|\s|=)\s*(-?\d*\.?\d+)\s*$", text)
    return float(match.group(1)) if match else None


def extract_single_number(text: str) -> Optional[float]:
    numbers = re.findall(r"-?\d*\.?\d+", text)
    return float(numbers[0]) if len(numbers) == 1 else None


def answers_match(predicted: Optional[str], expected: str) -> bool:
    if predicted == expected:
        return True
    pred_num = extract_single_number(str(predicted))
    exp_num = extract_single_number(str(expected))
    if pred_num is not None and exp_num is not None and pred_num == exp_num:
        return True
    pred_num = extract_last_number(str(predicted))
    exp_num = extract_last_number(str(expected))
    return pred_num is not None and exp_num is not None and pred_num == exp_num


def load_gsm8k(split: str = "train") -> List[Dict[str, str]]:
    """Load GSM8K and convert it to the trainer's prompt/answer format."""
    logger = get_logger()
    logger.info("Loading GSM8K dataset (%s split)...", split)
    data = load_dataset("openai/gsm8k", "main")[split]
    formatted_data = []
    for example in data:
        answer = extract_dataset_answer(example["answer"])
        if answer is None:
            continue
        prompt = build_prompt(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": example["question"]},
            ]
        )
        formatted_data.append({"prompt": prompt, "answer": answer})
    logger.info("Loaded %s examples", len(formatted_data))
    return formatted_data
