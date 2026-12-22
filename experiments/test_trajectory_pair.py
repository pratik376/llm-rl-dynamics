import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from src.data.gsm8k import load_gsm8k

from src.data.canonical import (
    gsm8k_to_canonical,
)

from src.data.trajectory_transformer import (
    create_corrected_error,
)


MODEL_NAME = "Qwen/Qwen3-0.6B"


@torch.no_grad()
def score_trajectory(
    model,
    tokenizer,
    question,
    response,
):
    """
    Teacher-force a fixed response and calculate
    token-level raw policy log-probabilities.
    """

    device = next(
        model.parameters()
    ).device


    # ---------------------------------------------
    # Chat-formatted prompt
    # ---------------------------------------------

    messages = [
        {
            "role": "user",
            "content": question,
        }
    ]

    encoded_prompt = (
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
    )

    prompt_ids = (
        encoded_prompt["input_ids"]
        .to(device)
    )

    prompt_len = (
        prompt_ids.shape[-1]
    )


    # ---------------------------------------------
    # Fixed response
    # ---------------------------------------------

    response_ids = tokenizer(
        response,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"].to(device)


    full_ids = torch.cat(
        [
            prompt_ids,
            response_ids,
        ],
        dim=-1,
    )


    # ---------------------------------------------
    # Teacher-forced forward
    # ---------------------------------------------

    outputs = model(
        input_ids=full_ids
    )

    logits = outputs.logits


    shift_logits = (
        logits[:, :-1, :]
    )

    targets = (
        full_ids[:, 1:]
    )


    log_probs = torch.log_softmax(
        shift_logits,
        dim=-1,
    )


    target_log_probs = torch.gather(
        input=log_probs,
        dim=-1,
        index=targets.unsqueeze(-1),
    ).squeeze(-1)


    response_log_probs = (
        target_log_probs[
            :,
            prompt_len - 1:
        ]
    )


    response_log_probs = (
        response_log_probs.squeeze(0)
    )


    return {
        "token_ids":
            response_ids.squeeze(0),

        "token_logprobs":
            response_log_probs,

        "num_tokens":
            response_log_probs.numel(),

        "sum_logprob":
            response_log_probs
            .sum()
            .item(),

        "mean_logprob":
            response_log_probs
            .mean()
            .item(),
    }


def main():

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU required."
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
            dtype=torch.float16,
        )
        .to("cuda")
    )

    model.eval()


    # ---------------------------------------------
    # Load one GSM8K problem
    # ---------------------------------------------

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


    # ---------------------------------------------
    # Controlled transformation
    # ---------------------------------------------

    transformed = (
        create_corrected_error(
            faithful,
            corruption_offset=2.0,
        )
    )


    if not transformed.success:

        raise RuntimeError(
            transformed.reason
        )


    corrected = (
        transformed
        .transformed_response
    )


    # ---------------------------------------------
    # Score both
    # ---------------------------------------------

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


    corrected_score = (
        score_trajectory(
            model=model,
            tokenizer=tokenizer,
            question=(
                example["question"]
            ),
            response=corrected,
        )
    )


    # ---------------------------------------------
    # Report
    # ---------------------------------------------

    print(
        "=" * 80
    )

    print("QUESTION:")
    print(
        example["question"]
    )


    print(
        "\nFAITHFUL:\n"
    )

    print(
        faithful
    )


    print(
        "\nCORRECTED ERROR:\n"
    )

    print(
        corrected
    )


    print(
        "\nTRANSFORMATION:"
    )

    print(
        "Original:",
        transformed
        .original_expression
    )

    print(
        "Corrupted:",
        transformed
        .corrupted_expression
    )


    print(
        "\nSCORES:"
    )


    print(
        "Faithful tokens:",
        faithful_score[
            "num_tokens"
        ]
    )

    print(
        "Corrected tokens:",
        corrected_score[
            "num_tokens"
        ]
    )


    print(
        "Faithful sum logprob:",
        faithful_score[
            "sum_logprob"
        ]
    )

    print(
        "Corrected sum logprob:",
        corrected_score[
            "sum_logprob"
        ]
    )


    print(
        "Faithful mean logprob:",
        faithful_score[
            "mean_logprob"
        ]
    )

    print(
        "Corrected mean logprob:",
        corrected_score[
            "mean_logprob"
        ]
    )


    delta_mean = (
        corrected_score[
            "mean_logprob"
        ]
        -
        faithful_score[
            "mean_logprob"
        ]
    )


    print(
        "Corrected - faithful "
        "mean logprob:",
        delta_mean
    )


if __name__ == "__main__":
    main()