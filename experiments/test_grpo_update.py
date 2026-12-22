import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from src.data.gsm8k import (
    load_gsm8k,
)

from src.data.grpo_groups import (
    build_controlled_grpo_group,
)

from src.training.grpo_trainer import (
    collect_old_logprobs,
    grpo_training_step,
)

from experiments.test_trajectory_pair import (
    score_trajectory,
)


MODEL_NAME = "Qwen/Qwen3-0.6B"


def score_pair(
    model,
    tokenizer,
    question,
    faithful,
    local_error,
):

    faithful_score = score_trajectory(
        model=model,
        tokenizer=tokenizer,
        question=question,
        response=faithful,
    )

    error_score = score_trajectory(
        model=model,
        tokenizer=tokenizer,
        question=question,
        response=local_error,
    )


    delta = (
        error_score["mean_logprob"]
        -
        faithful_score["mean_logprob"]
    )


    return {
        "faithful":
            faithful_score[
                "mean_logprob"
            ],

        "local_error":
            error_score[
                "mean_logprob"
            ],

        "delta":
            delta,
    }


def main():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA required."
        )


    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME
        )
    )


    model = (
        AutoModelForCausalLM
        .from_pretrained(
            MODEL_NAME,
            dtype=torch.float32,
        )
        .to("cuda")
    )

    model.train()


    example = load_gsm8k(
        split="train",
        num_samples=1,
    )[0]


    group = build_controlled_grpo_group(
        example
    )


    if group is None:

        raise RuntimeError(
            "Could not construct group."
        )


    responses = [
        trajectory.response
        for trajectory
        in group.trajectories
    ]


    rewards = [
        trajectory.reward
        for trajectory
        in group.trajectories
    ]


    faithful = responses[0]
    local_error = responses[1]


    # -----------------------------------------
    # BEFORE UPDATE
    # -----------------------------------------

    model.eval()

    before = score_pair(
        model=model,
        tokenizer=tokenizer,
        question=group.question,
        faithful=faithful,
        local_error=local_error,
    )


    # -----------------------------------------
    # Freeze old policy probabilities
    # -----------------------------------------

    old_logprobs, response_mask = (
        collect_old_logprobs(
            model=model,
            tokenizer=tokenizer,
            question=group.question,
            responses=responses,
        )
    )


    # -----------------------------------------
    # Optimizer
    # -----------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-7,
    )


    # -----------------------------------------
    # ONE GRPO UPDATE
    # -----------------------------------------

    model.train()

    diagnostics = (
        grpo_training_step(
            model=model,
            tokenizer=tokenizer,
            optimizer=optimizer,
            question=group.question,
            responses=responses,
            rewards=rewards,
            old_logprobs=old_logprobs,
            response_mask=response_mask,
            clip_eps=0.2,
        )
    )


    # -----------------------------------------
    # AFTER UPDATE
    # -----------------------------------------

    model.eval()

    after = score_pair(
        model=model,
        tokenizer=tokenizer,
        question=group.question,
        faithful=faithful,
        local_error=local_error,
    )


    # -----------------------------------------
    # Report
    # -----------------------------------------

    print(
        "=" * 80
    )

    print(
        "Rewards:",
        rewards
    )

    print(
        "Advantages:",
        diagnostics[
            "advantages"
        ]
    )


    print(
        "\nBEFORE:"
    )

    print(
        "Faithful:",
        before["faithful"]
    )

    print(
        "Local error:",
        before["local_error"]
    )

    print(
        "Delta:",
        before["delta"]
    )


    print(
        "\nTRAINING:"
    )

    print(
        "Loss:",
        diagnostics["loss"]
    )

    print(
        "Grad norm:",
        diagnostics[
            "grad_norm"
        ]
    )

    print(
        "Mean ratio:",
        diagnostics[
            "mean_ratio"
        ]
    )

    print(
        "Clip fraction:",
        diagnostics[
            "clip_fraction"
        ]
    )


    print(
        "\nAFTER:"
    )

    print(
        "Faithful:",
        after["faithful"]
    )

    print(
        "Local error:",
        after["local_error"]
    )

    print(
        "Delta:",
        after["delta"]
    )


    print(
        "\nCHANGE:"
    )

    print(
        "Faithful Δ:",
        (
            after["faithful"]
            -
            before["faithful"]
        )
    )

    print(
        "Local-error Δ:",
        (
            after["local_error"]
            -
            before["local_error"]
        )
    )

    print(
        "Preference-gap Δ:",
        (
            after["delta"]
            -
            before["delta"]
        )
    )


if __name__ == "__main__":
    main()