from src.data.trajectory_types import (
    TrajectoryType,
)

from src.data.trajectory_validator import (
    validate_trajectory,
)


def test_faithful_correct():

    response = """
48 / 2 = 24.
48 + 24 = 72.

Final Answer: 72
"""

    result = validate_trajectory(
        response=response,
        ground_truth="72",
        trajectory_type=(
            TrajectoryType.FAITHFUL
        ),
    )

    assert result.accepted
    assert result.final_answer_correct
    assert result.num_final_answers == 1


def test_faithful_wrong_answer():

    response = """
48 / 2 = 24.
48 + 24 = 70.

Final Answer: 70
"""

    result = validate_trajectory(
        response=response,
        ground_truth="72",
        trajectory_type=(
            TrajectoryType.FAITHFUL
        ),
    )

    assert not result.accepted

    assert (
        "expected_correct_final_answer"
        in result.reasons
    )


def test_corrected_error():

    response = """
Half of 48 is 26.

Wait, that was a mistake.
Half of 48 is actually 24.

48 + 24 = 72.

Final Answer: 72
"""

    result = validate_trajectory(
        response=response,
        ground_truth="72",
        trajectory_type=(
            TrajectoryType.CORRECTED_ERROR
        ),
    )

    assert result.accepted

    assert (
        result.has_correction_language
    )


def test_corrected_error_without_correction():

    response = """
Half of 48 is 24.
48 + 24 = 72.

Final Answer: 72
"""

    result = validate_trajectory(
        response=response,
        ground_truth="72",
        trajectory_type=(
            TrajectoryType.CORRECTED_ERROR
        ),
    )

    assert not result.accepted

    assert (
        "missing_correction_signal"
        in result.reasons
    )


def test_arithmetic_error():

    response = """
Half of 48 is 26.
48 + 26 = 74.

Final Answer: 74
"""

    result = validate_trajectory(
        response=response,
        ground_truth="72",
        trajectory_type=(
            TrajectoryType.ARITHMETIC_ERROR
        ),
    )

    assert result.accepted
    assert not result.final_answer_correct


def test_multiple_final_answers_rejected():

    response = """
48 + 24 = 72.

Final Answer: 70

Actually, Final Answer: 72
"""

    result = validate_trajectory(
        response=response,
        ground_truth="72",
        trajectory_type=(
            TrajectoryType.FAITHFUL
        ),
    )

    assert not result.accepted

    assert (
        "expected_exactly_one_final_answer"
        in result.reasons
    )