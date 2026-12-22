import re


def gsm8k_to_canonical(
    reference_solution: str,
    ground_truth: str,
) -> str:
    """
    Convert GSM8K reference solution into clean,
    human-readable reasoning.

    Removes:
        <<expression=result>>
        #### final-answer markers
    """

    reasoning = reference_solution


    # -----------------------------------------
    # Remove GSM8K calculator annotations
    #
    # Example:
    #
    # 48/2 = <<48/2=24>>24
    #
    # becomes:
    #
    # 48/2 = 24
    # -----------------------------------------

    reasoning = re.sub(
        r"<<[^<>]+>>",
        "",
        reasoning,
    )


    # -----------------------------------------
    # Remove GSM8K final answer marker
    # -----------------------------------------

    reasoning = re.sub(
        r"\s*####\s*[-+]?\d*\.?\d+\s*$",
        "",
        reasoning,
    )


    reasoning = reasoning.strip()


    return (
        reasoning
        + "\n\n"
        + f"Final Answer: {ground_truth}"
    )