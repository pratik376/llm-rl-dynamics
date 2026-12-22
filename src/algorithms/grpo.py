import torch


def compute_grpo_advantages(
    rewards: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Compute group-relative normalized advantages.

    rewards:
        shape [G]

    Returns:
        advantages shape [G]

    A_i = (R_i - mean(R)) / (std(R) + eps)
    """

    if rewards.ndim != 1:
        raise ValueError(
            "rewards must have shape [G]"
        )

    mean_reward = rewards.mean()

    std_reward = rewards.std(
        unbiased=False
    )

    advantages = (
        rewards - mean_reward
    ) / (
        std_reward + eps
    )

    return advantages


def compute_grpo_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_eps: float = 0.2,
):
    """
    Compute clipped GRPO policy objective.

    new_logprobs:
        [G, T]

    old_logprobs:
        [G, T]

    advantages:
        [G]

    response_mask:
        [G, T]

        1 = valid response token
        0 = padding

    Returns:
        loss
        diagnostics
    """

    if new_logprobs.shape != old_logprobs.shape:
        raise ValueError(
            "new_logprobs and old_logprobs "
            "must have the same shape"
        )

    if new_logprobs.shape != response_mask.shape:
        raise ValueError(
            "response_mask must match "
            "logprob shape"
        )

    if advantages.ndim != 1:
        raise ValueError(
            "advantages must have shape [G]"
        )

    if advantages.shape[0] != new_logprobs.shape[0]:
        raise ValueError(
            "advantages must have one value "
            "per trajectory"
        )


    # -----------------------------------------
    # Probability ratio
    #
    # rho = pi_new / pi_old
    #
    # log form:
    #
    # rho = exp(
    #     log_pi_new
    #     -
    #     log_pi_old
    # )
    # -----------------------------------------

    log_ratio = (
        new_logprobs
        - old_logprobs
    )

    ratio = torch.exp(
        log_ratio
    )


    # -----------------------------------------
    # Broadcast trajectory-level advantage
    #
    # [G]
    #
    # becomes
    #
    # [G, 1]
    # -----------------------------------------

    token_advantages = (
        advantages.unsqueeze(-1)
    )


    # -----------------------------------------
    # Unclipped objective
    # -----------------------------------------

    unclipped_objective = (
        ratio
        * token_advantages
    )


    # -----------------------------------------
    # Clipped ratio
    # -----------------------------------------

    clipped_ratio = torch.clamp(
        ratio,
        min=1.0 - clip_eps,
        max=1.0 + clip_eps,
    )


    clipped_objective = (
        clipped_ratio
        * token_advantages
    )


    # -----------------------------------------
    # PPO / GRPO clipped surrogate
    # -----------------------------------------

    surrogate = torch.minimum(
        unclipped_objective,
        clipped_objective,
    )


    # -----------------------------------------
    # Mask padding
    # -----------------------------------------

    mask = response_mask.to(
        dtype=surrogate.dtype
    )

    masked_surrogate = (
        surrogate * mask
    )


    valid_tokens = mask.sum()

    if valid_tokens.item() == 0:
        raise ValueError(
            "response_mask contains "
            "no valid tokens"
        )


    # -----------------------------------------
    # Gradient descent minimizes loss,
    # so negate the objective.
    # -----------------------------------------

    loss = -(
        masked_surrogate.sum()
        / valid_tokens
    )


    # -----------------------------------------
    # Diagnostics
    # -----------------------------------------

    with torch.no_grad():

        clipped = (
            (ratio < 1.0 - clip_eps)
            |
            (ratio > 1.0 + clip_eps)
        )

        clip_fraction = (
            (
                clipped.to(mask.dtype)
                * mask
            ).sum()
            / valid_tokens
        )


        mean_ratio = (
            (ratio * mask).sum()
            / valid_tokens
        )


        mean_abs_log_ratio = (
            (
                log_ratio.abs()
                * mask
            ).sum()
            / valid_tokens
        )


    diagnostics = {
        "mean_ratio":
            mean_ratio.item(),

        "clip_fraction":
            clip_fraction.item(),

        "mean_abs_log_ratio":
            mean_abs_log_ratio.item(),

        "valid_tokens":
            int(
                valid_tokens.item()
            ),
    }


    return loss, diagnostics