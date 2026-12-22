import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from src.data.gsm8k import (
    load_gsm8k,
)

from src.data.canonical import (
    gsm8k_to_canonical,
)

from src.data.trajectory_transformer import (
    create_local_error,
)

from experiments.test_trajectory_pair import (
    score_trajectory,
)


MODEL_NAME = "Qwen/Qwen3-0.6B"


def main():

    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME
        )
    )

    model = (
        AutoModelForCausalLM
        .from_pretrained(
            MODEL_NAME,
            dtype=torch.float16,
        )
        .to("cuda")
    )

    model.eval()


    example = load_gsm8k(
        split="train",
        num_samples=1,
    )[0]


    faithful = gsm8k_to_canonical(
        reference_solution=(
            example[
                "reference_solution"
            ]
        ),
        ground_truth=(
            example[
                "ground_truth"
            ]
        ),
    )


    transformation = (
        create_local_error(
            faithful,
            corruption_offset=2,
        )
    )


    if not transformation.success:

        raise RuntimeError(
            transformation.reason
        )


    local_error = (
        transformation
        .transformed_response
    )


    # -----------------------------------------
    # Verify final answer is unchanged
    # -----------------------------------------

    assert (
        "Final Answer: "
        + example["ground_truth"]
        in faithful
    )

    assert (
        "Final Answer: "
        + example["ground_truth"]
        in local_error
    )


    # -----------------------------------------
    # Score both
    # -----------------------------------------

    faithful_score = (
        score_trajectory(
            model=model,
            tokenizer=tokenizer,
            question=(
                example["question"]
            ),
            response=faithful,
        )
    )


    error_score = (
        score_trajectory(
            model=model,
            tokenizer=tokenizer,
            question=(
                example["question"]
            ),
            response=local_error,
        )
    )


    # -----------------------------------------
    # Print
    # -----------------------------------------

    print("=" * 80)

    print("QUESTION:")
    print(
        example["question"]
    )


    print("\nFAITHFUL:\n")

    print(
        faithful
    )


    print("\nLOCAL ERROR:\n")

    print(
        local_error
    )


    print("\nTRANSFORMATION:")

    print(
        transformation
        .original_expression
    )

    print(
        "→"
    )

    print(
        transformation
        .corrupted_expression
    )


    print("\nTOKEN COUNTS:")

    print(
        "Faithful:",
        faithful_score[
            "num_tokens"
        ]
    )

    print(
        "Local error:",
        error_score[
            "num_tokens"
        ]
    )


    print("\nMEAN LOGPROBS:")

    print(
        "Faithful:",
        faithful_score[
            "mean_logprob"
        ]
    )

    print(
        "Local error:",
        error_score[
            "mean_logprob"
        ]
    )


    print(
        "Difference:",
        (
            error_score[
                "mean_logprob"
            ]
            -
            faithful_score[
                "mean_logprob"
            ]
        )
    )


if __name__ == "__main__":
    main()