import torch

from src.algorithms.grpo import (
    compute_grpo_advantages,
    compute_grpo_loss,
)


def test_grpo_advantages():

    rewards = torch.tensor(
        [
            1.0,
            1.0,
            0.0,
            0.0,
        ]
    )

    advantages = (
        compute_grpo_advantages(
            rewards
        )
    )

    expected = torch.tensor(
        [
            1.0,
            1.0,
            -1.0,
            -1.0,
        ]
    )

    assert torch.allclose(
        advantages,
        expected,
        atol=1e-6,
    )


def test_ratio_is_one_before_update():

    old_logprobs = torch.tensor(
        [
            [-1.0, -2.0],
            [-0.5, -1.5],
        ]
    )

    new_logprobs = (
        old_logprobs.clone()
    )

    advantages = torch.tensor(
        [
            1.0,
            -1.0,
        ]
    )

    mask = torch.ones_like(
        old_logprobs
    )


    loss, diagnostics = (
        compute_grpo_loss(
            new_logprobs=(
                new_logprobs
            ),
            old_logprobs=(
                old_logprobs
            ),
            advantages=advantages,
            response_mask=mask,
            clip_eps=0.2,
        )
    )


    assert abs(
        diagnostics["mean_ratio"]
        - 1.0
    ) < 1e-6

    assert (
        diagnostics[
            "clip_fraction"
        ]
        == 0.0
    )


def test_positive_advantage():

    old = torch.tensor(
        [[-1.0]]
    )

    # Higher probability under
    # new policy.
    new = torch.tensor(
        [[-0.9]]
    )

    advantage = torch.tensor(
        [1.0]
    )

    mask = torch.ones_like(
        old
    )


    loss, _ = compute_grpo_loss(
        new_logprobs=new,
        old_logprobs=old,
        advantages=advantage,
        response_mask=mask,
    )


    # Positive advantage +
    # increased probability
    # gives negative loss.
    assert loss.item() < 0


def test_negative_advantage():

    old = torch.tensor(
        [[-1.0]]
    )

    new = torch.tensor(
        [[-0.9]]
    )

    advantage = torch.tensor(
        [-1.0]
    )

    mask = torch.ones_like(
        old
    )


    loss, _ = compute_grpo_loss(
        new_logprobs=new,
        old_logprobs=old,
        advantages=advantage,
        response_mask=mask,
    )


    assert loss.item() > 0


def test_clipping():

    old = torch.tensor(
        [[-2.0]]
    )

    # Very large probability increase.
    new = torch.tensor(
        [[0.0]]
    )

    advantage = torch.tensor(
        [1.0]
    )

    mask = torch.ones_like(
        old
    )


    _, diagnostics = (
        compute_grpo_loss(
            new_logprobs=new,
            old_logprobs=old,
            advantages=advantage,
            response_mask=mask,
            clip_eps=0.2,
        )
    )


    assert (
        diagnostics[
            "clip_fraction"
        ]
        == 1.0
    )


def test_padding_mask():

    old = torch.tensor(
        [
            [-1.0, -2.0, -10.0]
        ]
    )

    new = old.clone()

    advantage = torch.tensor(
        [1.0]
    )

    mask = torch.tensor(
        [
            [1.0, 1.0, 0.0]
        ]
    )


    _, diagnostics = (
        compute_grpo_loss(
            new_logprobs=new,
            old_logprobs=old,
            advantages=advantage,
            response_mask=mask,
        )
    )


    assert (
        diagnostics[
            "valid_tokens"
        ]
        == 2
    )