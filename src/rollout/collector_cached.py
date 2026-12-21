import torch

from src.rollout.collector import top_p_filter


@torch.no_grad()
def collect_single_rollout_cached(
    model,
    tokenizer,
    question,
    max_new_tokens=512,
    temperature=0.8,
    top_p=0.95,
):
    """
    Generate one rollout using KV-cached autoregressive decoding.

    Records:
        - generated token IDs
        - raw model log-probabilities
        - sampling log-probabilities
        - sampling-distribution entropy
    """

    device = next(model.parameters()).device


    # ------------------------------------------------
    # 1. Build Qwen chat prompt
    # ------------------------------------------------

    messages = [
        {
            "role": "user",
            "content": question,
        }
    ]

    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    prompt_ids = encoded["input_ids"].to(device)

    prompt_length = prompt_ids.shape[-1]


    # ------------------------------------------------
    # 2. Storage
    # ------------------------------------------------

    response_token_ids = []

    model_logprobs = []

    sampling_logprobs = []

    token_entropies = []


    # ------------------------------------------------
    # 3. PREFILL
    # ------------------------------------------------

    outputs = model(
        input_ids=prompt_ids,
        use_cache=True,
    )

    past_key_values = outputs.past_key_values

    # Last prompt position predicts first response token.
    raw_logits = outputs.logits[:, -1, :]


    stop_reason = None


    # ------------------------------------------------
    # 4. DECODE
    # ------------------------------------------------

    for _ in range(max_new_tokens):


        # --------------------------------------------
        # Raw model distribution
        # --------------------------------------------

        model_log_probs_all = torch.log_softmax(
            raw_logits,
            dim=-1,
        )


        # --------------------------------------------
        # Sampling distribution
        # --------------------------------------------

        sampling_logits = (
            raw_logits / temperature
        )

        if top_p < 1.0:

            sampling_logits = top_p_filter(
                sampling_logits,
                top_p=top_p,
            )


        sampling_log_probs_all = (
            torch.log_softmax(
                sampling_logits,
                dim=-1,
            )
        )

        sampling_probs = torch.exp(
            sampling_log_probs_all
        )


        # --------------------------------------------
        # Entropy
        # --------------------------------------------

        entropy_terms = torch.where(
            sampling_probs > 0,
            (
                sampling_probs
                * sampling_log_probs_all
            ),
            torch.zeros_like(
                sampling_probs
            ),
        )

        entropy = -entropy_terms.sum(
            dim=-1
        )


        # --------------------------------------------
        # Sample
        # --------------------------------------------

        next_token = torch.multinomial(
            sampling_probs,
            num_samples=1,
        )


        # --------------------------------------------
        # Gather sampled-token probabilities
        # --------------------------------------------

        sampled_model_logprob = torch.gather(
            model_log_probs_all,
            dim=-1,
            index=next_token,
        )

        sampled_sampling_logprob = torch.gather(
            sampling_log_probs_all,
            dim=-1,
            index=next_token,
        )


        token_id = next_token.item()


        # --------------------------------------------
        # Save
        # --------------------------------------------

        response_token_ids.append(
            token_id
        )

        model_logprobs.append(
            sampled_model_logprob.item()
        )

        sampling_logprobs.append(
            sampled_sampling_logprob.item()
        )

        token_entropies.append(
            entropy.item()
        )


        # --------------------------------------------
        # EOS
        # --------------------------------------------

        if (
            tokenizer.eos_token_id
            is not None
            and token_id
            == tokenizer.eos_token_id
        ):

            stop_reason = "eos"

            break


        # --------------------------------------------
        # KV-CACHED DECODE
        #
        # Only feed the NEW token.
        # --------------------------------------------

        outputs = model(
            input_ids=next_token,
            past_key_values=past_key_values,
            use_cache=True,
        )

        past_key_values = (
            outputs.past_key_values
        )

        raw_logits = (
            outputs.logits[:, -1, :]
        )


    # ------------------------------------------------
    # 5. Truncation
    # ------------------------------------------------

    if stop_reason is None:
        stop_reason = "max_tokens"


    # ------------------------------------------------
    # 6. Decode response
    # ------------------------------------------------

    response = tokenizer.decode(
        response_token_ids,
        skip_special_tokens=True,
    )


    return {
        "prompt": question,

        "prompt_length":
            prompt_length,

        "response":
            response,

        "response_token_ids":
            response_token_ids,

        "model_logprobs":
            model_logprobs,

        "sampling_logprobs":
            sampling_logprobs,

        "token_entropies":
            token_entropies,

        "response_length":
            len(response_token_ids),

        "stop_reason":
            stop_reason,

        "temperature":
            temperature,

        "top_p":
            top_p,
    }


@torch.no_grad()
def collect_rollouts_cached(
    model,
    tokenizer,
    question,
    group_size=4,
    max_new_tokens=512,
    temperature=0.8,
    top_p=0.95,
):

    rollouts = []

    for rollout_id in range(
        group_size
    ):

        rollout = (
            collect_single_rollout_cached(
                model=model,
                tokenizer=tokenizer,
                question=question,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        )

        rollout["rollout_id"] = (
            rollout_id
        )

        rollouts.append(
            rollout
        )

    return rollouts