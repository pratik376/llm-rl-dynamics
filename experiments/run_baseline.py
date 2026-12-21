import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.gsm8k import load_gsm8k
from src.data.prompts import build_math_prompt
from src.rewards.math_verifier import (
    extract_final_answer,
    has_final_answer,
    verify_math_answer,
)

from src.rollout.collector_cached import (
    collect_rollouts_cached,
)
from src.rollout.rescorer import rescore_response


def set_seed(seed: int):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_rescore_diagnostics(
    rollout_model_logprobs,
    rescored_logprobs,
):
    """
    Compare raw model log-probs recorded during
    autoregressive rollout against teacher-forced
    full-sequence rescoring.

    Before any model update, these should be very close.
    """

    rollout_logprobs = torch.tensor(
        rollout_model_logprobs,
        dtype=torch.float32,
        device=rescored_logprobs.device,
    )

    rescored_logprobs = rescored_logprobs.float()

    if rollout_logprobs.shape != rescored_logprobs.shape:

        raise ValueError(
            "Rollout/rescore shape mismatch: "
            f"{rollout_logprobs.shape} vs "
            f"{rescored_logprobs.shape}"
        )


    # rescore - rollout
    delta = (
        rescored_logprobs
        - rollout_logprobs
    )

    abs_delta = delta.abs()


    # PPO / GRPO-style probability ratio
    ratio = torch.exp(delta)


    return {
        "mean_abs_logprob_delta":
            abs_delta.mean().item(),

        "median_abs_logprob_delta":
            abs_delta.median().item(),

        "max_abs_logprob_delta":
            abs_delta.max().item(),

        "p95_abs_logprob_delta":
            torch.quantile(
                abs_delta,
                0.95,
            ).item(),

        "ratio_mean":
            ratio.mean().item(),

        "ratio_min":
            ratio.min().item(),

        "ratio_max":
            ratio.max().item(),

        "mean_abs_ratio_minus_one":
            (ratio - 1.0).abs().mean().item(),
    }


def run_baseline(
    model_name="Qwen/Qwen3-0.6B",
    num_prompts=10,
    group_size=4,
    max_new_tokens=256,
    temperature=0.8,
    top_p=0.95,
    seed=42,
    output_path="results/raw/baseline/pilot.jsonl",
):

    # --------------------------------------------------
    # 1. Reproducibility
    # --------------------------------------------------

    set_seed(seed)


    # --------------------------------------------------
    # 2. Device
    # --------------------------------------------------

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is required for this experiment."
        )

    device = torch.device("cuda")

    print(
        "GPU:",
        torch.cuda.get_device_name(0)
    )


    # --------------------------------------------------
    # 3. Load model
    # --------------------------------------------------

    print(
        "\nLoading model:",
        model_name
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16,
    ).to(device)

    model.eval()


    # --------------------------------------------------
    # 4. Load dataset
    # --------------------------------------------------

    examples = load_gsm8k(
        split="train",
        num_samples=num_prompts,
    )

    print(
        f"\nLoaded {len(examples)} prompts"
    )


    # --------------------------------------------------
    # 5. Output directory
    # --------------------------------------------------

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------
    # 6. Run experiment
    # --------------------------------------------------

    total_rollouts = (
        len(examples) * group_size
    )

    completed = 0
    correct_count = 0


    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output_file:

        for problem_index, example in enumerate(examples):

            question = example["question"]
            ground_truth = example["ground_truth"]

            prompt = build_math_prompt(
                question
            )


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
                "ID:",
                example["problem_id"]
            )


            # ------------------------------------------
            # Generate group
            # ------------------------------------------

            rollouts =collect_rollouts_cached (
                model=model,
                tokenizer=tokenizer,
                question=prompt,
                group_size=group_size,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
        
            )


            # ------------------------------------------
            # Process each trajectory
            # ------------------------------------------

            for rollout in rollouts:

                response = rollout["response"]

                extracted_answer = (
                    extract_final_answer(
                        response
                    )
                )

                correct = verify_math_answer(
                    response,
                    ground_truth,
                )

                reward = (
                    1.0 if correct else 0.0
                )

                if rollout["stop_reason"] == "max_tokens":

                    trajectory_status = "truncated"

                elif correct:

                    trajectory_status = "completed_correct"

                else:

                    trajectory_status = "completed_incorrect"


                # --------------------------------------
                # Teacher-forced rescore
                # --------------------------------------

                rescored_logprobs = (
                    rescore_response(
                        model=model,
                        tokenizer=tokenizer,
                        question=prompt,
                        response_token_ids=(
                            rollout[
                                "response_token_ids"
                            ]
                        ),
                    )
                )


                # --------------------------------------
                # Correctness invariant
                # --------------------------------------

                expected_length = (
                    rollout["response_length"]
                )

                if (
                    len(rescored_logprobs)
                    != expected_length
                ):

                    raise RuntimeError(
                        "Rescore length mismatch "
                        f"for "
                        f"{example['problem_id']} "
                        f"rollout "
                        f"{rollout['rollout_id']}"
                    )


                # --------------------------------------
                # Rollout/rescore diagnostics
                # --------------------------------------

                diagnostics = (
                    compute_rescore_diagnostics(
                        rollout[
                            "model_logprobs"
                        ],
                        rescored_logprobs,
                    )
                )


                # --------------------------------------
                # Trajectory-level statistics
                # --------------------------------------

                token_entropies = (
                    rollout[
                        "token_entropies"
                    ]
                )

                if len(token_entropies) > 0:

                    mean_entropy = float(
                        np.mean(
                            token_entropies
                        )
                    )

                    max_entropy = float(
                        np.max(
                            token_entropies
                        )
                    )

                else:

                    mean_entropy = None
                    max_entropy = None


                # --------------------------------------
                # Final record
                # --------------------------------------

                record = {
                    "problem_id":
                        example["problem_id"],

                    "stop_reason":
                        rollout["stop_reason"],

                    "trajectory_status":
                       trajectory_status,
                    

                    "rollout_id":
                        rollout["rollout_id"],

                    "question":
                        question,

                    "prompt":
                        prompt,

                    "ground_truth":
                        ground_truth,

                    "response":
                        response,

                    "response_token_ids":
                        rollout[
                            "response_token_ids"
                        ],

                    "model_logprobs":
                        rollout[
                            "model_logprobs"
                        ],

                    "sampling_logprobs":
                        rollout[
                            "sampling_logprobs"
                        ],

                    "token_entropies":
                        token_entropies,

                    "rescore_logprobs":
                        rescored_logprobs
                        .detach()
                        .cpu()
                        .tolist(),

                    "response_length":
                        rollout[
                            "response_length"
                        ],

                    "mean_token_entropy":
                        mean_entropy,

                    "max_token_entropy":
                        max_entropy,

                    "extracted_answer":
                        extracted_answer,

                    "correct":
                        bool(correct),

                    "reward":
                        reward,

                    "temperature":
                        temperature,

                    "top_p":
                        top_p,

                    "seed":
                        seed,

                    "model_name":
                        model_name,

                    "dtype":
                        "float16",

                    **diagnostics,
                }


                output_file.write(
                    json.dumps(record)
                    + "\n"
                )

                output_file.flush()


                # --------------------------------------
                # Progress
                # --------------------------------------

                completed += 1

                if correct:
                    correct_count += 1


                print(
                    f"  rollout "
                    f"stop={rollout['stop_reason']} | "
                    f"status={trajectory_status} | "
                    f"{rollout['rollout_id']} | "
                    f"length="
                    f"{rollout['response_length']} | "
                    f"reward={reward:.0f} | "
                    f"mean_delta="
                    f"{diagnostics['mean_abs_logprob_delta']:.6f} | "
                    f"max_delta="
                    f"{diagnostics['max_abs_logprob_delta']:.6f}"
                )


    # --------------------------------------------------
    # 7. Experiment summary
    # --------------------------------------------------

    accuracy = (
        correct_count / completed
        if completed > 0
        else 0.0
    )

    print(
        "\n"
        + "=" * 80
    )

    print("BASELINE COMPLETE")

    print(
        "Trajectories:",
        completed,
        "/",
        total_rollouts,
    )

    print(
        "Correct:",
        correct_count,
    )

    print(
        "Accuracy:",
        round(accuracy, 4),
    )

    print(
        "Results:",
        output_path,
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen3-0.6B",
    )

    parser.add_argument(
        "--num-prompts",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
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
            "results/raw/"
            "baseline/pilot.jsonl"
        ),
    )

    args = parser.parse_args()

    run_baseline(
        model_name=args.model_name,
        num_prompts=args.num_prompts,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        output_path=args.output_path,
    )