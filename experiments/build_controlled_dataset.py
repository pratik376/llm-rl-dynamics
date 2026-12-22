import argparse
import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from src.data.gsm8k import load_gsm8k

from src.data.trajectory_types import (
    TrajectoryType,
)

from src.data.trajectory_generator import (
    build_trajectory_generation_prompt,
)

from src.data.trajectory_validator import (
    validate_trajectory,
)

from src.rollout.collector_cached import (
    collect_single_rollout_cached,
)


CONTROLLED_TYPES = [
    TrajectoryType.FAITHFUL,
    TrajectoryType.SHORTCUT,
    TrajectoryType.REDUNDANT,
    TrajectoryType.CORRECTED_ERROR,
]


def build_dataset(
    model_name="Qwen/Qwen3-0.6B",
    num_problems=5,
    max_new_tokens=512,
    temperature=0.8,
    top_p=0.95,
    seed=42,
    output_path=(
        "data/controlled/"
        "controlled_v0.jsonl"
    ),
):

    # ---------------------------------------------
    # Reproducibility
    # ---------------------------------------------

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU required."
        )


    # ---------------------------------------------
    # Model
    # ---------------------------------------------

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )

    print(
        "Loading:",
        model_name
    )


    tokenizer = (
        AutoTokenizer.from_pretrained(
            model_name
        )
    )


    model = (
        AutoModelForCausalLM
        .from_pretrained(
            model_name,
            dtype=torch.float16,
        )
        .to("cuda")
    )

    model.eval()


    # ---------------------------------------------
    # GSM8K
    # ---------------------------------------------

    examples = load_gsm8k(
        split="train",
        num_samples=num_problems,
    )


    # ---------------------------------------------
    # Output
    # ---------------------------------------------

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    accepted_count = 0
    rejected_count = 0


    # ---------------------------------------------
    # Generate candidates
    # ---------------------------------------------

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:


        for problem_index, example in enumerate(
            examples
        ):

            print(
                "\n"
                + "=" * 80
            )

            print(
                f"Problem "
                f"{problem_index + 1}/"
                f"{len(examples)}"
            )

            print(
                example["problem_id"]
            )


            for trajectory_type in CONTROLLED_TYPES:

                generation_prompt = (
                    build_trajectory_generation_prompt(
                        question=(
                            example["question"]
                        ),
                        reference_solution=(
                            example[
                                "reference_solution"
                            ]
                        ),
                        trajectory_type=(
                            trajectory_type
                        ),
                    )
                )


                # -------------------------------------
                # Generate candidate
                # -------------------------------------

                rollout = (
                    collect_single_rollout_cached(
                        model=model,
                        tokenizer=tokenizer,
                        question=generation_prompt,
                        max_new_tokens=(
                            max_new_tokens
                        ),
                        temperature=temperature,
                        top_p=top_p,
                    )
                )


                response = rollout[
                    "response"
                ]


                # -------------------------------------
                # Validate
                # -------------------------------------

                validation = (
                    validate_trajectory(
                        response=response,
                        ground_truth=(
                            example[
                                "ground_truth"
                            ]
                        ),
                        trajectory_type=(
                            trajectory_type
                        ),
                    )
                )


                if validation.accepted:
                    accepted_count += 1
                else:
                    rejected_count += 1


                # -------------------------------------
                # Record
                # -------------------------------------

                record = {

                    "problem_id":
                        example["problem_id"],

                    "question":
                        example["question"],

                    "ground_truth":
                        example["ground_truth"],

                    "reference_solution":
                        example[
                            "reference_solution"
                        ],

                    "trajectory_type":
                        trajectory_type.value,

                    "response":
                        response,

                    "response_length":
                        rollout[
                            "response_length"
                        ],

                    "stop_reason":
                        rollout[
                            "stop_reason"
                        ],

                    "final_answer":
                        validation.final_answer,

                    "final_answer_correct":
                        validation
                        .final_answer_correct,

                    "num_final_answers":
                        validation
                        .num_final_answers,

                    "has_correction_language":
                        validation
                        .has_correction_language,

                    "accepted":
                        validation.accepted,

                    "rejection_reasons":
                        validation.reasons,

                    "model_name":
                        model_name,

                    "temperature":
                        temperature,

                    "top_p":
                        top_p,

                    "seed":
                        seed,
                }


                output_file.write(
                    json.dumps(record)
                    + "\n"
                )

                output_file.flush()


                print(
                    trajectory_type.value,
                    "| accepted=",
                    validation.accepted,
                    "| answer=",
                    validation.final_answer,
                    "| correct=",
                    validation.final_answer_correct,
                    "| length=",
                    rollout[
                        "response_length"
                    ],
                    "| stop=",
                    rollout[
                        "stop_reason"
                    ],
                )


    # ---------------------------------------------
    # Summary
    # ---------------------------------------------

    print(
        "\n"
        + "=" * 80
    )

    print(
        "CONTROLLED DATASET V0 COMPLETE"
    )

    print(
        "Accepted:",
        accepted_count
    )

    print(
        "Rejected:",
        rejected_count
    )

    print(
        "Total:",
        accepted_count
        + rejected_count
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
        default=5,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--output-path",
        type=str,
        default=(
            "data/controlled/"
            "controlled_v0.jsonl"
        ),
    )

    args = parser.parse_args()


    build_dataset(
        num_problems=(
            args.num_problems
        ),
        max_new_tokens=(
            args.max_new_tokens
        ),
        seed=args.seed,
        output_path=(
            args.output_path
        ),
    )