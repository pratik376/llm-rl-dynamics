import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from src.data.gsm8k import load_gsm8k
from src.data.canonical import gsm8k_to_canonical
from src.data.trajectory_transformer import (
    create_corrected_error,
)

from experiments.test_trajectory_pair import (
    score_trajectory,
)


MODEL_NAME = "Qwen/Qwen3-0.6B"


def print_token_scores(
    tokenizer,
    score,
    title,
):

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

    token_ids = score["token_ids"]
    logprobs = score["token_logprobs"]

    for i in range(len(token_ids)):

        token = tokenizer.decode(
            [token_ids[i].item()]
        )

        print(
            f"{i:03d}",
            repr(token),
            "logp=",
            round(
                logprobs[i].item(),
                4,
            ),
        )


def main():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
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
            example["reference_solution"]
        ),
        ground_truth=(
            example["ground_truth"]
        ),
    )


    transformation = create_corrected_error(
        faithful,
        corruption_offset=2.0,
    )

    if not transformation.success:
        raise RuntimeError(
            transformation.reason
        )


    corrected = (
        transformation.transformed_response
    )


    faithful_score = score_trajectory(
        model=model,
        tokenizer=tokenizer,
        question=example["question"],
        response=faithful,
    )


    corrected_score = score_trajectory(
        model=model,
        tokenizer=tokenizer,
        question=example["question"],
        response=corrected,
    )


    print("\nQUESTION:")
    print(example["question"])

    print("\nOriginal expression:")
    print(
        transformation.original_expression
    )

    print("\nCorrupted expression:")
    print(
        transformation.corrupted_expression
    )


    print_token_scores(
        tokenizer,
        faithful_score,
        "FAITHFUL TOKEN LOG-PROBABILITIES",
    )


    print_token_scores(
        tokenizer,
        corrected_score,
        "CORRECTED-ERROR TOKEN LOG-PROBABILITIES",
    )


if __name__ == "__main__":
    main()