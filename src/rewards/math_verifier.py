import re
from typing import Optional


def extract_final_answer(response: str) -> Optional[str]:
    """
    Extract the final numeric answer from a model-generated response.

    Returns:
        str: extracted answer
        None: if no numeric answer can be found
    """

    if not response:
        return None

    text = response.strip()

    # Pattern 1:
    # \boxed{42}
    boxed_matches = re.findall(
        r"\\boxed\{([^{}]+)\}",
        text
    )

    if boxed_matches:
        return boxed_matches[-1].strip()


    # Pattern 2:
    # "final answer is 42"
    # "answer = 42"
    # "answer: 42"
    answer_matches = re.findall(
        r"(?:final\s+answer|answer)\s*(?:is|=|:)?\s*"
        r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        text,
        flags=re.IGNORECASE
    )

    if answer_matches:
        return answer_matches[-1].strip()


    # Pattern 3:
    # Fallback: take the last numeric value appearing
    numbers = re.findall(
        r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?",
        text
    )

    if numbers:
        return numbers[-1]

    return None


def normalize_answer(answer: str) -> Optional[float]:
    """
    Convert extracted answer into a numeric representation.
    """

    if answer is None:
        return None

    try:
        return float(answer.strip())
    except (ValueError, TypeError):
        return None


def verify_math_answer(
    response: str,
    ground_truth: str,
    tolerance: float = 1e-6
) -> bool:
    """
    Verify whether a model-generated response matches
    the numerical ground-truth answer.
    """

    predicted = extract_final_answer(response)

    predicted_value = normalize_answer(predicted)
    ground_truth_value = normalize_answer(ground_truth)

    if predicted_value is None:
        return False

    if ground_truth_value is None:
        return False

    return abs(
        predicted_value - ground_truth_value
    ) <= tolerance


def math_reward(
    response: str,
    ground_truth: str
) -> float:
    """
    Binary reward for RL training.
    """

    return 1.0 if verify_math_answer(
        response,
        ground_truth
    ) else 0.0


def has_final_answer(response: str) -> bool:

    if not response:
        return False

    return bool(
        re.search(
            r"final\s+answer\s*:\s*"
            r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
            r"\s*END",
            response,
            flags=re.IGNORECASE,
        )
    )