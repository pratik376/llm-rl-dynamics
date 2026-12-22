from src.data.canonical import (
    gsm8k_to_canonical,
)


def test_gsm8k_to_canonical():

    reference = """
Natalia sold 48/2 = <<48/2=24>>24 clips in May.
Natalia sold 48+24 = <<48+24=72>>72 clips altogether.
#### 72
"""

    result = gsm8k_to_canonical(
        reference_solution=reference,
        ground_truth="72",
    )

    assert "<<" not in result
    assert ">>" not in result
    assert "####" not in result

    assert "48/2 = 24" in result
    assert "48+24 = 72" in result

    assert result.endswith(
        "Final Answer: 72"
    )