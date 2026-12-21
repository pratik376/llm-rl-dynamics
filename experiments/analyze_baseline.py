import argparse
import json

import numpy as np


def load_records(path):

    records = []

    with open(path, "r", encoding="utf-8") as f:

        for line in f:
            records.append(
                json.loads(line)
            )

    return records


def mean(values):

    if not values:
        return float("nan")

    return float(np.mean(values))


def analyze(path):

    records = load_records(path)

    print("=" * 70)
    print("BASELINE ANALYSIS")
    print("=" * 70)

    print("Trajectories:", len(records))

    rewards = [
        r["reward"]
        for r in records
    ]

    lengths = [
        r["response_length"]
        for r in records
    ]

    deltas = [
        r["mean_abs_logprob_delta"]
        for r in records
    ]

    entropies = [
        r["mean_token_entropy"]
        for r in records
        if r["mean_token_entropy"] is not None
    ]

    print("\nOverall")
    print("Accuracy:", mean(rewards))
    print("Mean length:", mean(lengths))
    print("Mean entropy:", mean(entropies))
    print("Mean logprob mismatch:", mean(deltas))


    # --------------------------------------------------
    # Termination behavior
    # --------------------------------------------------

    print("\nTermination")

    stop_reasons = sorted(
        set(
            r["stop_reason"]
            for r in records
        )
    )

    for reason in stop_reasons:

        subset = [
            r for r in records
            if r["stop_reason"] == reason
        ]

        print(
            reason,
            "| n =", len(subset),
            "| accuracy =", round(
                mean([
                    r["reward"]
                    for r in subset
                ]),
                4,
            ),
            "| mean length =", round(
                mean([
                    r["response_length"]
                    for r in subset
                ]),
                2,
            ),
            "| mean mismatch =", round(
                mean([
                    r["mean_abs_logprob_delta"]
                    for r in subset
                ]),
                6,
            ),
        )


    # --------------------------------------------------
    # Correct vs incorrect
    # --------------------------------------------------

    print("\nCorrectness")

    for reward in [0.0, 1.0]:

        subset = [
            r for r in records
            if r["reward"] == reward
        ]

        if not subset:
            continue

        label = (
            "correct"
            if reward == 1.0
            else "incorrect"
        )

        print(
            label,
            "| n =", len(subset),
            "| mean length =", round(
                mean([
                    r["response_length"]
                    for r in subset
                ]),
                2,
            ),
            "| mean entropy =", round(
                mean([
                    r["mean_token_entropy"]
                    for r in subset
                    if r["mean_token_entropy"]
                    is not None
                ]),
                4,
            ),
            "| mean mismatch =", round(
                mean([
                    r["mean_abs_logprob_delta"]
                    for r in subset
                ]),
                6,
            ),
        )


    # --------------------------------------------------
    # Simple correlations
    # --------------------------------------------------

    print("\nCorrelations")

    if len(records) >= 2:

        length_delta_corr = np.corrcoef(
            lengths,
            deltas,
        )[0, 1]

        print(
            "length vs mismatch:",
            round(
                float(length_delta_corr),
                4,
            ),
        )

        if len(entropies) == len(records):

            entropy_delta_corr = np.corrcoef(
                entropies,
                deltas,
            )[0, 1]

            print(
                "entropy vs mismatch:",
                round(
                    float(entropy_delta_corr),
                    4,
                ),
            )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "path",
        type=str,
    )

    args = parser.parse_args()

    analyze(args.path)