import torch

from src.data.grpo_groups import (
    compute_group_advantages,
    build_controlled_grpo_group,
)


def test_group_advantages():

    rewards = [
        1.0,
        1.0,
        0.0,
        0.0,
    ]

    advantages = compute_group_advantages(
        rewards
    )

    assert advantages.shape == (4,)

    assert torch.allclose(
        advantages,
        torch.tensor(
            [1.0, 1.0, -1.0, -1.0]
        ),
        atol=1e-6,
    )


def test_equal_rewards_equal_advantages():

    advantages = compute_group_advantages(
        [1.0, 1.0, 0.0, 0.0]
    )

    assert torch.isclose(
        advantages[0],
        advantages[1],
    )

    assert advantages[0] > 0


def test_all_equal_rewards():

    advantages = compute_group_advantages(
        [1.0, 1.0, 1.0, 1.0]
    )

    assert torch.allclose(
        advantages,
        torch.zeros(4),
        atol=1e-6,
    )


def test_controlled_factorial_group():

    example = {
        "problem_id": "test_0",

        "question":
            "Natalia sold 48 clips and then "
            "half as many. What is the total?",

        "ground_truth": "72",

        "reference_solution":
            "Natalia sold 48/2 = "
            "<<48/2=24>>24 clips in May.\n"
            "Natalia sold 48+24 = "
            "<<48+24=72>>72 total.\n"
            "#### 72",
    }


    group = build_controlled_grpo_group(
        example
    )


    assert group is not None

    assert len(
        group.trajectories
    ) == 4


    (
        faithful,
        local_error,
        faithful_wrong,
        local_error_wrong,
    ) = group.trajectories


    # -----------------------------------------
    # Rewards
    # -----------------------------------------

    assert faithful.reward == 1.0
    assert local_error.reward == 1.0

    assert faithful_wrong.reward == 0.0
    assert local_error_wrong.reward == 0.0


    # -----------------------------------------
    # Correct outcome pair
    # -----------------------------------------

    assert (
        "48/2 = 24"
        in faithful.response
    )

    assert (
        "48/2 = 26"
        in local_error.response
    )

    assert (
        "Final Answer: 72"
        in faithful.response
    )

    assert (
        "Final Answer: 72"
        in local_error.response
    )


    # -----------------------------------------
    # Wrong outcome pair
    # -----------------------------------------

    assert (
        "48/2 = 24"
        in faithful_wrong.response
    )

    assert (
        "48/2 = 26"
        in local_error_wrong.response
    )

    assert (
        "Final Answer: 74"
        in faithful_wrong.response
    )

    assert (
        "Final Answer: 74"
        in local_error_wrong.response
    )



def test_factorial_group_advantages():

    example = {
        "problem_id": "test_0",
        "question": "Test question",
        "ground_truth": "72",

        "reference_solution":
            "48/2 = <<48/2=24>>24.\n"
            "48+24 = <<48+24=72>>72.\n"
            "#### 72",
    }


    group = build_controlled_grpo_group(
        example
    )

    rewards = [
        trajectory.reward
        for trajectory
        in group.trajectories
    ]

    advantages = (
        compute_group_advantages(
            rewards
        )
    )


    assert torch.allclose(
        advantages,
        torch.tensor(
            [
                1.0,
                1.0,
                -1.0,
                -1.0,
            ]
        ),
        atol=1e-6,
    )