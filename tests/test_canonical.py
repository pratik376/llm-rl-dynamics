from src.data.canonical import (
    gsm8k_to_canonical,
)


def test_gsm8k_to_canonical():

    reference = (
        "Half of 48 is 24. "
        "48 + 24 = 72. "
        "#### 72"
    )

    result = gsm8k_to_canonical(
        reference_solution=reference,
        ground_truth="72",
    )

    assert "####" not in result

    assert result.endswith(
        "Final Answer: 72"
    )