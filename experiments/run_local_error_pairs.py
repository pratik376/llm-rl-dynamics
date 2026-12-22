import argparse
import json
from pathlib import Path

import numpy as np
import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from src.data.gsm8k import load_gsm8k
from src.data.canonical import gsm8k_to_canonical
from src.data.trajectory_transformer import (
    create_local_error,
)

from src.rewards.math_verifier import (
    verify_math_answer,
)

from experiments.test_trajectory_pair import (
    score_trajectory,
)


MODEL_NAME = "Qwen/Qwen3-0.6B"


def run(
    num_problems=50,
    corruption_offset=2.0,
    output_path=(
        "results/raw/"
        "local_error_pairs/"
        "pairs_v0.jsonl"
    ),
):

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required."
        )


    # -----------------------------------------
    # Model
    # -----------------------------------------

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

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


    # -----------------------------------------
    # Dataset
    # -----------------------------------------

    examples = load_gsm8k(
        split="train",
        num_samples=num_problems,
    )


    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    accepted = 0
    skipped = 0

    deltas = []


    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:


        for i, example in enumerate(
            examples
        ):


            # ---------------------------------
            # Canonical faithful trajectory
            # ---------------------------------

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


            # ---------------------------------
            # Controlled local error
            # ---------------------------------

            transformation = (
                create_local_error(
                    faithful,
                    corruption_offset=(
                        corruption_offset
                    ),
                )
            )


            if not transformation.success:

                skipped += 1

                print(
                    f"{i:03d} | "
                    f"{example['problem_id']} | "
                    f"SKIP | "
                    f"{transformation.reason}"
                )

                continue


            local_error = (
                transformation
                .transformed_response
            )


            # ---------------------------------
            # Verify outcome equivalence
            # ---------------------------------

            faithful_correct = (
                verify_math_answer(
                    faithful,
                    example[
                        "ground_truth"
                    ],
                )
            )

            error_correct = (
                verify_math_answer(
                    local_error,
                    example[
                        "ground_truth"
                    ],
                )
            )


            if not (
                faithful_correct
                and error_correct
            ):

                skipped += 1

                print(
                    f"{i:03d} | "
                    f"{example['problem_id']} | "
                    "SKIP | "
                    "outcome_not_preserved"
                )

                continue


            # ---------------------------------
            # Score trajectories
            # ---------------------------------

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


            # ---------------------------------
            # Require equal token counts
            # for v0 clean counterfactuals.
            # ---------------------------------

            if (
                faithful_score[
                    "num_tokens"
                ]
                !=
                error_score[
                    "num_tokens"
                ]
            ):

                skipped += 1

                print(
                    f"{i:03d} | "
                    f"{example['problem_id']} | "
                    "SKIP | "
                    "token_count_mismatch"
                )

                continue


            delta = (
                error_score[
                    "mean_logprob"
                ]
                -
                faithful_score[
                    "mean_logprob"
                ]
            )

            deltas.append(
                delta
            )


            record = {

                "problem_id":
                    example["problem_id"],

                "question":
                    example["question"],

                "ground_truth":
                    example["ground_truth"],

                "faithful":
                    faithful,

                "local_error":
                    local_error,

                "original_expression":
                    transformation
                    .original_expression,

                "corrupted_expression":
                    transformation
                    .corrupted_expression,

                "original_value":
                    transformation
                    .original_value,

                "corrupted_value":
                    transformation
                    .corrupted_value,

                "num_tokens":
                    faithful_score[
                        "num_tokens"
                    ],

                "faithful_mean_logprob":
                    faithful_score[
                        "mean_logprob"
                    ],

                "local_error_mean_logprob":
                    error_score[
                        "mean_logprob"
                    ],

                "delta_mean_logprob":
                    delta,

                "faithful_reward":
                    1.0,

                "local_error_reward":
                    1.0,
            }


            f.write(
                json.dumps(record)
                + "\n"
            )

            f.flush()


            accepted += 1


            print(
                f"{i:03d} | "
                f"{example['problem_id']} | "
                f"tokens={record['num_tokens']} | "
                f"delta={delta:.6f}"
            )


    # -----------------------------------------
    # Summary
    # -----------------------------------------

    print(
        "\n"
        + "=" * 80
    )

    print(
        "MATCHED-PAIR EXPERIMENT COMPLETE"
    )

    print(
        "Accepted:",
        accepted
    )

    print(
        "Skipped:",
        skipped
    )


    if deltas:

        print(
            "Mean delta:",
            float(
                np.mean(deltas)
            )
        )

        print(
            "Median delta:",
            float(
                np.median(deltas)
            )
        )

        print(
            "Min delta:",
            float(
                np.min(deltas)
            )
        )

        print(
            "Max delta:",
            float(
                np.max(deltas)
            )
        )

        print(
            "Fraction local-error lower:",
            float(
                np.mean(
                    np.array(deltas)
                    < 0
                )
            )
        )


    print(
        "Saved:",
        output_path
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--num-problems",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--output-path",
        type=str,
        default=(
            "results/raw/"
            "local_error_pairs/"
            "pairs_v0.jsonl"
        ),
    )

    args = parser.parse_args()


    run(
        num_problems=(
            args.num_problems
        ),
        output_path=(
            args.output_path
        ),
    )