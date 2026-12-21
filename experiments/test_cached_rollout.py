import torch

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from src.data.gsm8k import load_gsm8k
from src.data.prompts import build_math_prompt

from src.rollout.collector_cached import (
    collect_single_rollout_cached,
)

from src.rollout.rescorer import (
    rescore_response,
)


MODEL_NAME = "Qwen/Qwen3-0.6B"


def main():

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)


    tokenizer = (
        AutoTokenizer.from_pretrained(
            MODEL_NAME
        )
    )

    model = (
        AutoModelForCausalLM
        .from_pretrained(
            MODEL_NAME,
            dtype=torch.float16,
        )
        .to("cuda")
    )

    model.eval()


    examples = load_gsm8k(
        split="train",
        num_samples=1,
    )

    prompt = build_math_prompt(
        examples[0]["question"]
    )


    rollout = (
        collect_single_rollout_cached(
            model=model,
            tokenizer=tokenizer,
            question=prompt,
            max_new_tokens=512,
            temperature=0.8,
            top_p=0.95,
        )
    )


    rescored = rescore_response(
        model=model,
        tokenizer=tokenizer,
        question=prompt,
        response_token_ids=(
            rollout[
                "response_token_ids"
            ]
        ),
    )


    rollout_logprobs = torch.tensor(
        rollout["model_logprobs"],
        device=rescored.device,
        dtype=torch.float32,
    )

    rescored = rescored.float()


    delta = (
        rescored
        - rollout_logprobs
    )


    print(
        "Response length:",
        rollout["response_length"]
    )

    print(
        "Stop reason:",
        rollout["stop_reason"]
    )

    print(
        "Mean absolute delta:",
        delta.abs().mean().item()
    )

    print(
        "Max absolute delta:",
        delta.abs().max().item()
    )

    print(
        "\nResponse:\n"
    )

    print(
        rollout["response"]
    )


if __name__ == "__main__":
    main()