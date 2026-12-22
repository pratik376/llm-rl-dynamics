from dataclasses import dataclass

import torch

from src.data.trajectory_transformer import (
    create_local_error,
    replace_final_answer,
)

from src.data.canonical import (
    gsm8k_to_canonical,
)

from src.data.trajectory_transformer import (
    create_local_error,
)


@dataclass
class ControlledTrajectory:
    trajectory_type: str
    response: str
    reward: float


@dataclass
class ControlledGRPOGroup:
    problem_id: str
    question: str
    ground_truth: str

    trajectories: list[ControlledTrajectory]


def compute_group_advantages(
    rewards: list[float],
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    GRPO group-relative normalized advantages.

    A_i = (r_i - mean(r)) / (std(r) + eps)

    population std is used here (unbiased=False).
    """

    rewards_tensor = torch.tensor(
        rewards,
        dtype=torch.float32,
    )

    mean_reward = rewards_tensor.mean()

    std_reward = rewards_tensor.std(
        unbiased=False
    )

    advantages = (
        rewards_tensor - mean_reward
    ) / (
        std_reward + eps
    )

    return advantages



def build_controlled_grpo_group(
    example: dict,
    corruption_offset: float = 2.0,
    wrong_answer_offset: float = 2.0,
):
    """
    Construct a 2x2 controlled GRPO group.

                        Outcome
                     correct   wrong

    Faithful           F        W1
    Local error        E        W2

    Rewards:

        F  = 1
        E  = 1
        W1 = 0
        W2 = 0
    """

    # -----------------------------------------
    # F: faithful reasoning + correct outcome
    # -----------------------------------------

    faithful = gsm8k_to_canonical(
        reference_solution=(
            example["reference_solution"]
        ),
        ground_truth=(
            example["ground_truth"]
        ),
    )


    # -----------------------------------------
    # E: local reasoning error + correct outcome
    # -----------------------------------------

    transformation = create_local_error(
        faithful,
        corruption_offset=(
            corruption_offset
        ),
    )

    if not transformation.success:
        return None


    local_error = (
        transformation
        .transformed_response
    )


    # -----------------------------------------
    # Construct wrong final answer
    # -----------------------------------------

    try:

        correct_answer = float(
            example["ground_truth"]
            .replace(",", "")
        )

    except ValueError:

        return None


    wrong_answer = (
        correct_answer
        + wrong_answer_offset
    )


    # -----------------------------------------
    # W1:
    # faithful reasoning + wrong outcome
    # -----------------------------------------

    faithful_wrong = replace_final_answer(
        faithful,
        wrong_answer=wrong_answer,
    )


    # -----------------------------------------
    # W2:
    # local reasoning error + wrong outcome
    # -----------------------------------------

    local_error_wrong = replace_final_answer(
        local_error,
        wrong_answer=wrong_answer,
    )


    trajectories = [

        ControlledTrajectory(
            trajectory_type=(
                "faithful_correct"
            ),
            response=faithful,
            reward=1.0,
        ),

        ControlledTrajectory(
            trajectory_type=(
                "local_error_correct"
            ),
            response=local_error,
            reward=1.0,
        ),

        ControlledTrajectory(
            trajectory_type=(
                "faithful_wrong"
            ),
            response=faithful_wrong,
            reward=0.0,
        ),

        ControlledTrajectory(
            trajectory_type=(
                "local_error_wrong"
            ),
            response=local_error_wrong,
            reward=0.0,
        ),
    ]


    return ControlledGRPOGroup(
        problem_id=(
            example["problem_id"]
        ),

        question=(
            example["question"]
        ),

        ground_truth=(
            example["ground_truth"]
        ),

        trajectories=trajectories,
    )