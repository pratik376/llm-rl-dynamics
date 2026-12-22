import re


def gsm8k_to_canonical(
    reference_solution: str,
    ground_truth: str,
) -> str:
    """
    Convert a GSM8K reference solution into a canonical
    trajectory ending with exactly one Final Answer line.
    """

    # Remove GSM8K's final-answer marker.
    reasoning = re.sub(
        r"\s*####\s*[-+]?\d*\.?\d+\s*$",
        "",
        reference_solution,
    ).strip()

    return (
        reasoning
        + "\n\n"
        + f"Final Answer: {ground_truth}"
    )