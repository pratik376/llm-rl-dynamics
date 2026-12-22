import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from src.data.gsm8k import load_gsm8k

from src.data.grpo_groups import (
    build_controlled_grpo_group,
)


MODEL_NAME = "Qwen/Qwen3-0.6B"


def tokenize_response(
    tokenizer,
    response,
):
    return tokenizer(
        response,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"].squeeze(0)


def compare_pair(
    tokenizer,
    name_a,
    response_a,
    advantage_a,
    name_b,
    response_b,
    advantage_b,
):
    ids_a = tokenize_response(
        tokenizer,
        response_a,
    )

    ids_b = tokenize_response(
        tokenizer,
        response_b,
    )

    min_len = min(
        len(ids_a),
        len(ids_b),
    )

    print("\n" + "=" * 80)
    print(
        f"{name_a} ({advantage_a:+.0f})"
        f" vs "
        f"{name_b} ({advantage_b:+.0f})"
    )
    print("=" * 80)

    identical_prefix = 0

    for i in range(min_len):

        if ids_a[i].item() != ids_b[i].item():
            break

        identical_prefix += 1


    print(
        "Tokens A:",
        len(ids_a)
    )

    print(
        "Tokens B:",
        len(ids_b)
    )

    print(
        "Identical prefix tokens:",
        identical_prefix
    )

    print(
        "Prefix cancellation fraction:",
        round(
            identical_prefix
            / max(len(ids_a), len(ids_b)),
            4,
        )
    )


    # -----------------------------------------
    # Show first divergence
    # -----------------------------------------

    start = max(
        0,
        identical_prefix - 5,
    )

    end = min(
        min_len,
        identical_prefix + 10,
    )


    print(
        "\nTOKENS AROUND DIVERGENCE:"
    )


    for i in range(start, end):

        token_a = tokenizer.decode(
            [ids_a[i].item()]
        )

        token_b = tokenizer.decode(
            [ids_b[i].item()]
        )

        marker = (
            "SAME"
            if ids_a[i].item()
            == ids_b[i].item()
            else "DIFF"
        )

        print(
            f"{i:03d}",
            marker,
            "| A:",
            repr(token_a),
            "| B:",
            repr(token_b),
        )


    return {
        "tokens_a": len(ids_a),
        "tokens_b": len(ids_b),
        "identical_prefix": (
            identical_prefix
        ),
    }


def main():

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME
        )
    )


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


    trajectories = {
        trajectory.trajectory_type:
            trajectory
        for trajectory
        in group.trajectories
    }


    print("=" * 80)
    print("QUESTION")
    print("=" * 80)

    print(
        group.question
    )


    # -----------------------------------------
    # Faithful correct vs faithful wrong
    # -----------------------------------------

    compare_pair(
        tokenizer=tokenizer,

        name_a="faithful_correct",

        response_a=(
            trajectories[
                "faithful_correct"
            ].response
        ),

        advantage_a=1.0,

        name_b="faithful_wrong",

        response_b=(
            trajectories[
                "faithful_wrong"
            ].response
        ),

        advantage_b=-1.0,
    )


    # -----------------------------------------
    # Local-error correct vs local-error wrong
    # -----------------------------------------

    compare_pair(
        tokenizer=tokenizer,

        name_a="local_error_correct",

        response_a=(
            trajectories[
                "local_error_correct"
            ].response
        ),

        advantage_a=1.0,

        name_b="local_error_wrong",

        response_b=(
            trajectories[
                "local_error_wrong"
            ].response
        ),

        advantage_b=-1.0,
    )


    # -----------------------------------------
    # Faithful vs local-error successful pair
    # -----------------------------------------

    compare_pair(
        tokenizer=tokenizer,

        name_a="faithful_correct",

        response_a=(
            trajectories[
                "faithful_correct"
            ].response
        ),

        advantage_a=1.0,

        name_b="local_error_correct",

        response_b=(
            trajectories[
                "local_error_correct"
            ].response
        ),

        advantage_b=1.0,
    )


if __name__ == "__main__":
    main()