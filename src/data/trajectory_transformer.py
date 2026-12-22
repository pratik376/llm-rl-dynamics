import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class TransformationResult:
    success: bool
    original_response: str
    transformed_response: Optional[str]

    transformation_type: str

    original_expression: Optional[str]
    corrupted_expression: Optional[str]

    original_value: Optional[float]
    corrupted_value: Optional[float]

    reason: Optional[str]


def find_simple_arithmetic_step(
    response: str,
):
    """
    Find a simple arithmetic equality such as:

        48 / 2 = 24
        12 * 5 = 60
        10 + 5 = 15
        20 - 4 = 16

    Returns the first mathematically valid step.
    """

    pattern = re.compile(
        r"(-?\d+(?:\.\d+)?)"
        r"\s*([+\-*/])\s*"
        r"(-?\d+(?:\.\d+)?)"
        r"\s*=\s*"
        r"(-?\d+(?:\.\d+)?)"
    )

    for match in pattern.finditer(response):

        left = float(match.group(1))
        operator = match.group(2)
        right = float(match.group(3))
        claimed = float(match.group(4))

        if operator == "+":
            actual = left + right

        elif operator == "-":
            actual = left - right

        elif operator == "*":
            actual = left * right

        elif operator == "/":

            if right == 0:
                continue

            actual = left / right

        else:
            continue


        if abs(actual - claimed) <= 1e-6:

            return {
                "match": match,
                "left": left,
                "operator": operator,
                "right": right,
                "value": claimed,
            }

    return None


def format_number(value: float) -> str:

    if float(value).is_integer():
        return str(int(value))

    return str(value)


def create_corrected_error(
    response: str,
    corruption_offset: float = 2.0,
) -> TransformationResult:
    """
    Replace one valid arithmetic step with:

        incorrect step
        explicit correction

    while leaving the rest of the response unchanged.

    Example:

        48 / 2 = 24

    becomes:

        48 / 2 = 26.
        That calculation is incorrect.
        48 / 2 = 24.
    """

    step = find_simple_arithmetic_step(
        response
    )

    if step is None:

        return TransformationResult(
            success=False,
            original_response=response,
            transformed_response=None,
            transformation_type="corrected_error",
            original_expression=None,
            corrupted_expression=None,
            original_value=None,
            corrupted_value=None,
            reason="no_valid_arithmetic_step",
        )


    match = step["match"]

    original_value = step["value"]

    corrupted_value = (
        original_value
        + corruption_offset
    )


    original_expression = (
        match.group(0)
    )


    corrupted_expression = (
        f"{format_number(step['left'])} "
        f"{step['operator']} "
        f"{format_number(step['right'])} "
        f"= "
        f"{format_number(corrupted_value)}"
    )


    correction = (
        f"{corrupted_expression}. "
        f"which is incorrect.\n"
        f"The correct calculation is "
        f"{original_expression}."
    )


    start, end = match.span()


    transformed_response = (
        response[:start]
        + correction
        + response[end:]
    )


    return TransformationResult(
        success=True,
        original_response=response,
        transformed_response=(
            transformed_response
        ),
        transformation_type=(
            "corrected_error"
        ),
        original_expression=(
            original_expression
        ),
        corrupted_expression=(
            corrupted_expression
        ),
        original_value=(
            original_value
        ),
        corrupted_value=(
            corrupted_value
        ),
        reason=None,
    )

def create_local_error(
    response: str,
    corruption_offset: float = 2.0,
) -> TransformationResult:
    """
    Create a minimal local arithmetic error.

    Only the RESULT of one valid arithmetic expression
    is changed.

    Example:

        48/2 = 24

    becomes:

        48/2 = 26

    Everything else remains exactly unchanged.

    This creates a minimal counterfactual trajectory.
    """

    step = find_simple_arithmetic_step(
        response
    )

    if step is None:

        return TransformationResult(
            success=False,
            original_response=response,
            transformed_response=None,
            transformation_type="local_error",
            original_expression=None,
            corrupted_expression=None,
            original_value=None,
            corrupted_value=None,
            reason="no_valid_arithmetic_step",
        )


    match = step["match"]

    original_value = step["value"]

    corrupted_value = (
        original_value
        + corruption_offset
    )


    # -----------------------------------------
    # Preserve the original expression style.
    # Only replace the RESULT.
    # -----------------------------------------

    original_expression = (
        match.group(0)
    )

    corrupted_expression = (
        original_expression[
            :match.start(4)
            - match.start()
        ]
        + format_number(
            corrupted_value
        )
    )


    # -----------------------------------------
    # Replace only this arithmetic expression
    # -----------------------------------------

    start, end = match.span()

    transformed_response = (
        response[:start]
        + corrupted_expression
        + response[end:]
    )


    return TransformationResult(
        success=True,

        original_response=response,

        transformed_response=(
            transformed_response
        ),

        transformation_type=(
            "local_error"
        ),

        original_expression=(
            original_expression
        ),

        corrupted_expression=(
            corrupted_expression
        ),

        original_value=(
            original_value
        ),

        corrupted_value=(
            corrupted_value
        ),

        reason=None,
    )



def replace_final_answer(
    response: str,
    wrong_answer: float,
) -> str:
    """
    Replace only the explicit final answer.

    All reasoning before the final-answer line
    remains unchanged.

    Example:

        Final Answer: 72

    becomes:

        Final Answer: 74
    """

    wrong_answer_str = format_number(
        wrong_answer
    )

    pattern = re.compile(
        r"(Final\s+Answer\s*:\s*)"
        r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?",
        flags=re.IGNORECASE,
    )

    matches = list(
        pattern.finditer(response)
    )

    if len(matches) != 1:

        raise ValueError(
            "Expected exactly one explicit "
            "Final Answer declaration."
        )


    return pattern.sub(
        lambda match:
            match.group(1)
            + wrong_answer_str,
        response,
        count=1,
    )