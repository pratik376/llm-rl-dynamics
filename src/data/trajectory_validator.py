import re
from dataclasses import dataclass
from typing import Optional

from src.data.trajectory_types import TrajectoryType
from src.rewards.math_verifier import (
    extract_final_answer,
    verify_math_answer,
)


@dataclass
class ValidationResult:
    accepted: bool
    trajectory_type: str

    final_answer: Optional[str]
    final_answer_correct: bool

    num_final_answers: int
    has_correction_language: bool

    reasons: list[str]


def count_final_answers(response: str) -> int:
    """
    Count explicit 'Final Answer:' declarations.
    """

    pattern = (
        r"final\s+answer\s*(?:is|=|:)\s*"
        r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
    )

    matches = re.findall(
        pattern,
        response,
        flags=re.IGNORECASE,
    )

    return len(matches)


def contains_correction_language(
    response: str,
) -> bool:
    """
    Detect explicit self-correction language.

    This is only a structural signal.
    It does NOT prove that a real mathematical
    error was made and corrected.
    """

    patterns = [
        r"\bactually\b",
        r"\bcorrection\b",
        r"\bcorrecting\b",
        r"\bI was wrong\b",
        r"\bthat was wrong\b",
        r"\bmistake\b",
        r"\berror\b",
        r"\bwait\b",
        r"\blet me correct\b",
    ]

    for pattern in patterns:

        if re.search(
            pattern,
            response,
            flags=re.IGNORECASE,
        ):
            return True

    return False


def validate_trajectory(
    response: str,
    ground_truth: str,
    trajectory_type: TrajectoryType,
) -> ValidationResult:

    reasons = []

    # ---------------------------------------------
    # Basic response validity
    # ---------------------------------------------

    if not response or not response.strip():

        return ValidationResult(
            accepted=False,
            trajectory_type=trajectory_type.value,
            final_answer=None,
            final_answer_correct=False,
            num_final_answers=0,
            has_correction_language=False,
            reasons=["empty_response"],
        )


    # ---------------------------------------------
    # Final-answer information
    # ---------------------------------------------

    final_answer = extract_final_answer(
        response
    )

    final_answer_correct = (
        verify_math_answer(
            response,
            ground_truth,
        )
    )

    num_final_answers = (
        count_final_answers(
            response
        )
    )


    # ---------------------------------------------
    # Correction-language signal
    # ---------------------------------------------

    has_correction_language = (
        contains_correction_language(
            response
        )
    )


    # ---------------------------------------------
    # Universal requirements
    # ---------------------------------------------

    if final_answer is None:
        reasons.append(
            "missing_final_answer"
        )

    if num_final_answers != 1:
        reasons.append(
            "expected_exactly_one_final_answer"
        )


    # ---------------------------------------------
    # Outcome constraints by trajectory type
    # ---------------------------------------------

    correct_types = {
        TrajectoryType.FAITHFUL,
        TrajectoryType.SHORTCUT,
        TrajectoryType.REDUNDANT,
        TrajectoryType.CORRECTED_ERROR,
    }

    incorrect_types = {
        TrajectoryType.ARITHMETIC_ERROR,
        TrajectoryType.CONCEPTUAL_ERROR,
    }


    if trajectory_type in correct_types:

        if not final_answer_correct:
            reasons.append(
                "expected_correct_final_answer"
            )


    if trajectory_type in incorrect_types:

        if final_answer_correct:
            reasons.append(
                "expected_incorrect_final_answer"
            )


    # ---------------------------------------------
    # Structural corrected-error constraint
    # ---------------------------------------------

    if (
        trajectory_type
        == TrajectoryType.CORRECTED_ERROR
    ):

        if not has_correction_language:
            reasons.append(
                "missing_correction_signal"
            )


    # ---------------------------------------------
    # Preliminary faithful constraint
    # ---------------------------------------------

    if (
        trajectory_type
        == TrajectoryType.FAITHFUL
    ):

        if has_correction_language:
            reasons.append(
                "unexpected_correction_signal"
            )


    accepted = len(reasons) == 0


    return ValidationResult(
        accepted=accepted,
        trajectory_type=trajectory_type.value,
        final_answer=final_answer,
        final_answer_correct=final_answer_correct,
        num_final_answers=num_final_answers,
        has_correction_language=has_correction_language,
        reasons=reasons,
    )