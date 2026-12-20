import re

from src.rewards.math_verifier import (
    extract_final_answer,
    verify_math_answer,
    math_reward,
)


def test_boxed_answer():

    response = "After solving the problem, we get \\boxed{42}."

    assert extract_final_answer(response) == "42"
    assert verify_math_answer(response, "42")


def test_answer_statement():

    response = "Therefore, the final answer is 17."

    assert verify_math_answer(response, "17")


def test_decimal_equivalence():

    response = "The answer is 4.0"

    assert verify_math_answer(response, "4")


def test_wrong_answer():

    response = "The answer is 5."

    assert not verify_math_answer(response, "4")


def test_reward():

    response = "Therefore, \\boxed{12}"

    assert math_reward(response, "12") == 1.0
    assert math_reward(response, "13") == 0.0


def test_no_answer():

    response = "I am unable to solve this problem."

    assert extract_final_answer(response) is None
    assert not verify_math_answer(response, "10")


def test_final_answer_format():

    assert verify_math_answer(
        "Some reasoning...\nFinal Answer: 72",
        "72"
    )

def has_final_answer(response: str) -> bool:

    if not response:
        return False

    return bool(
        re.search(
            r"final\s+answer\s*(?:is|=|:)\s*"
            r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?",
            response,
            flags=re.IGNORECASE,
        )
    )