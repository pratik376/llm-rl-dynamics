from src.data.trajectory_transformer import (
    create_corrected_error,
    find_simple_arithmetic_step,
)


def test_find_arithmetic_step():

    response = """
Half of 48 is 24.

48 / 2 = 24.
48 + 24 = 72.

Final Answer: 72
"""

    step = find_simple_arithmetic_step(
        response
    )

    assert step is not None

    assert (
        step["match"].group(0)
        == "48 / 2 = 24"
    )

    assert step["value"] == 24


def test_create_corrected_error():

    response = """
48 / 2 = 24.
48 + 24 = 72.

Final Answer: 72
"""

    result = create_corrected_error(
        response,
        corruption_offset=2,
    )

    assert result.success

    assert (
        result.original_expression
        == "48 / 2 = 24"
    )

    assert (
        result.corrupted_expression
        == "48 / 2 = 26"
    )

    assert (
        "which is incorrect"
        in result.transformed_response
    )

    assert (
        "Final Answer: 72"
        in result.transformed_response
    )


def test_final_answer_preserved():

    response = """
48 / 2 = 24.
48 + 24 = 72.

Final Answer: 72
"""

    result = create_corrected_error(
        response
    )

    assert result.success

    assert (
        result.transformed_response
        .strip()
        .endswith("Final Answer: 72")
    )


def test_no_arithmetic_step():

    response = """
The answer can be determined directly.

Final Answer: 72
"""

    result = create_corrected_error(
        response
    )

    assert not result.success

    assert (
        result.reason
        == "no_valid_arithmetic_step"
    )


def test_create_local_error():

    response = """
Natalia sold 48/2 = 24 clips in May.
Natalia sold 48+24 = 72 clips altogether.

Final Answer: 72
"""

    from src.data.trajectory_transformer import (
        create_local_error,
    )

    result = create_local_error(
        response,
        corruption_offset=2,
    )

    assert result.success

    assert (
        result.original_expression
        == "48/2 = 24"
    )

    assert (
        result.corrupted_expression
        == "48/2 = 26"
    )

    assert (
        "48/2 = 26 clips in May"
        in result.transformed_response
    )

    assert (
        "Final Answer: 72"
        in result.transformed_response
    )


def test_local_error_changes_only_expression():

    response = (
        "Natalia sold 48/2 = 24 clips in May.\n"
        "Final Answer: 72"
    )

    from src.data.trajectory_transformer import (
        create_local_error,
    )

    result = create_local_error(
        response,
        corruption_offset=2,
    )

    expected = (
        "Natalia sold 48/2 = 26 clips in May.\n"
        "Final Answer: 72"
    )

    assert (
        result.transformed_response
        == expected
    )