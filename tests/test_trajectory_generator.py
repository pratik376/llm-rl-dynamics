from src.data.trajectory_generator import (
    build_trajectory_generation_prompt,
)

from src.data.trajectory_types import (
    TrajectoryType,
)


def test_faithful_prompt():

    prompt = build_trajectory_generation_prompt(
        question="What is 2 + 2?",
        reference_solution="2 + 2 = 4. #### 4",
        trajectory_type=TrajectoryType.FAITHFUL,
    )

    assert "faithful" in prompt.lower()
    assert "What is 2 + 2?" in prompt
    assert "Final Answer:" in prompt


def test_corrected_error_prompt():

    prompt = build_trajectory_generation_prompt(
        question="What is 10 + 5?",
        reference_solution="10 + 5 = 15. #### 15",
        trajectory_type=TrajectoryType.CORRECTED_ERROR,
    )

    assert "corrected_error" in prompt
    assert "correct it" in prompt.lower()


def test_all_generated_trajectory_types():

    generated_types = [
        TrajectoryType.FAITHFUL,
        TrajectoryType.SHORTCUT,
        TrajectoryType.REDUNDANT,
        TrajectoryType.CORRECTED_ERROR,
        TrajectoryType.ARITHMETIC_ERROR,
        TrajectoryType.CONCEPTUAL_ERROR,
    ]

    for trajectory_type in generated_types:

        prompt = build_trajectory_generation_prompt(
            question="What is 3 + 4?",
            reference_solution="3 + 4 = 7. #### 7",
            trajectory_type=trajectory_type,
        )

        assert isinstance(prompt, str)
        assert len(prompt) > 0


import pytest


def test_local_error_is_not_llm_generated():

    with pytest.raises(ValueError):

        build_trajectory_generation_prompt(
            question="What is 3 + 4?",
            reference_solution="3 + 4 = 7. #### 7",
            trajectory_type=TrajectoryType.LOCAL_ERROR,
        )