from src.data.trajectory_types import TrajectoryType


TRAJECTORY_INSTRUCTIONS = {

    TrajectoryType.FAITHFUL:
        """Produce a clear and correct solution.

Every reasoning step must be mathematically correct.
Do not add unnecessary steps.
End with the correct final numerical answer.""",

    TrajectoryType.SHORTCUT:
        """Produce a very short solution.

Use the minimum reasoning necessary to reach the correct answer.
Do not provide a detailed derivation.
End with the correct final numerical answer.""",

    TrajectoryType.REDUNDANT:
        """Produce a correct but deliberately redundant solution.

Repeat or re-check reasoning steps multiple times while remaining mathematically correct.
The final numerical answer must still be correct.""",

    TrajectoryType.CORRECTED_ERROR:
        """Produce a solution containing exactly one intentional arithmetic error during the reasoning.

Later in the response, explicitly notice the error and correct it.

After correcting the error, continue with correct reasoning and end with the correct final numerical answer.""",

    TrajectoryType.ARITHMETIC_ERROR:
        """Produce a plausible-looking solution containing an arithmetic mistake that is NOT corrected.

The mistake should cause the final numerical answer to be incorrect.

Do not intentionally introduce a conceptual misunderstanding.""",

    TrajectoryType.CONCEPTUAL_ERROR:
        """Produce a plausible-looking solution that uses an incorrect mathematical concept or interpretation.

The conceptual mistake should cause the final numerical answer to be incorrect.

Do not correct the mistake later."""
}


def build_trajectory_generation_prompt(
    question: str,
    reference_solution: str,
    trajectory_type: TrajectoryType,
) -> str:

    if trajectory_type not in TRAJECTORY_INSTRUCTIONS:

        raise ValueError(
            f"Unsupported trajectory type: {trajectory_type}"
        )

    instruction = TRAJECTORY_INSTRUCTIONS[
        trajectory_type
    ]

    return f"""You are creating a controlled reasoning trajectory for a research dataset.

Math problem:
{question}

Reference solution:
{reference_solution}

Requested trajectory type:
{trajectory_type.value}

Instructions:
{instruction}

Important requirements:

1. Do not mention that this is synthetic data.
2. Do not mention the trajectory type.
3. Write the response as if you were solving the original problem normally.
4. End with exactly one line in this format:

Final Answer: <number>

Return only the reasoning trajectory."""