from datasets import load_dataset


def extract_ground_truth(answer: str) -> str:
    """
    GSM8K answers end with:
        #### <final answer>
    """

    if "####" not in answer:
        raise ValueError(
            f"Could not find final answer in: {answer}"
        )

    return answer.split("####")[-1].strip()


def load_gsm8k(
    split="train",
    num_samples=None,
):

    dataset = load_dataset(
        "openai/gsm8k",
        "main",
        split=split,
    )

    if num_samples is not None:
        dataset = dataset.select(
            range(min(num_samples, len(dataset)))
        )

    examples = []

    for idx, item in enumerate(dataset):

        examples.append(
            {
                "problem_id": f"gsm8k_{split}_{idx}",
                "question": item["question"],
                "ground_truth": extract_ground_truth(
                    item["answer"]
                ),
                "reference_solution": item["answer"],
            }
        )

    return examples