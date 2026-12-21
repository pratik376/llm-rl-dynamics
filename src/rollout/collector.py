import torch


def top_p_filter(logits, top_p=0.95):
    """
    Keep the smallest set of highest-probability tokens
    whose cumulative probability reaches top_p.
    """

    sorted_logits, sorted_indices = torch.sort(
        logits,
        descending=True,
        dim=-1,
    )

    sorted_probs = torch.softmax(
        sorted_logits,
        dim=-1,
    )

    cumulative_probs = torch.cumsum(
        sorted_probs,
        dim=-1,
    )

    remove_mask = cumulative_probs > top_p

    # Shift the mask so the first token crossing
    # the threshold is still retained.
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False

    sorted_logits = sorted_logits.masked_fill(
        remove_mask,
        float("-inf"),
    )

    filtered_logits = torch.full_like(
        logits,
        float("-inf"),
    )

    filtered_logits.scatter_(
        dim=-1,
        index=sorted_indices,
        src=sorted_logits,
    )

    return filtered_logits


@torch.no_grad()
def collect_single_rollout(
    model,
    tokenizer,
    question,
    max_new_tokens=256,
    temperature=0.8,
    top_p=0.95,
    stop_fn=None,
):
    """
    Generate one autoregressive rollout.

    Records:
        - generated token IDs
        - raw model log-probabilities
        - sampling log-probabilities
        - sampling-distribution entropy

    stop_fn:
        Optional function that receives the current decoded
        response and returns True when generation should stop.
    """

    device = next(model.parameters()).device

    # ------------------------------------------------
    # 1. Tokenize prompt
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

    

    current_ids = prompt_ids.clone()

    prompt_length = prompt_ids.shape[-1]

    response_token_ids = []

    # Log-probability under the distribution actually
    # used for sampling after temperature + top-p.
    sampling_logprobs = []

    # Log-probability under the raw model distribution.
    model_logprobs = []

    # Entropy of the actual sampling distribution.
    token_entropies = []


    # ------------------------------------------------
    # 2. Autoregressive rollout
    # ------------------------------------------------

    stop_reason = None

    for _ in range(max_new_tokens):

        outputs = model(
            input_ids=current_ids
        )

        # Shape:
        # (1, current_sequence_length, vocab_size)
        logits = outputs.logits


        # ------------------------------------------------
        # Next-token raw logits
        # ------------------------------------------------

        raw_logits = logits[:, -1, :]

        # Shape:
        # (1, vocab_size)


        # ------------------------------------------------
        # Raw model log-probabilities
        # ------------------------------------------------

        model_log_probs_all = torch.log_softmax(
            raw_logits,
            dim=-1,
        )


        # ------------------------------------------------
        # Build sampling distribution
        # ------------------------------------------------

        sampling_logits = raw_logits / temperature

        if top_p < 1.0:

            sampling_logits = top_p_filter(
                sampling_logits,
                top_p=top_p,
            )


        sampling_log_probs_all = torch.log_softmax(
            sampling_logits,
            dim=-1,
        )

        sampling_probs = torch.exp(
            sampling_log_probs_all
        )


        # ------------------------------------------------
        # Sampling-distribution entropy
        # ------------------------------------------------

        # Some top-p-filtered positions have:
        #
        # probability = 0
        # log_probability = -inf
        #
        # Avoid 0 * -inf producing NaN.

        entropy_terms = torch.where(
            sampling_probs > 0,
            sampling_probs * sampling_log_probs_all,
            torch.zeros_like(sampling_probs),
        )

        entropy = -entropy_terms.sum(
            dim=-1
        )


        # ------------------------------------------------
        # Sample next token
        # ------------------------------------------------

        next_token = torch.multinomial(
            sampling_probs,
            num_samples=1,
        )

        # Shape:
        # (1, 1)


        # ------------------------------------------------
        # Gather log-probability of sampled token
        # ------------------------------------------------

        sampled_sampling_logprob = torch.gather(
            input=sampling_log_probs_all,
            dim=-1,
            index=next_token,
        )

        sampled_model_logprob = torch.gather(
            input=model_log_probs_all,
            dim=-1,
            index=next_token,
        )


        # ------------------------------------------------
        # Save rollout information
        # ------------------------------------------------

        token_id = next_token.item()

        response_token_ids.append(
            token_id
        )

        sampling_logprobs.append(
            sampled_sampling_logprob.item()
        )

        model_logprobs.append(
            sampled_model_logprob.item()
        )

        token_entropies.append(
            entropy.item()
        )


        # ------------------------------------------------
        # Append sampled token to sequence
        # ------------------------------------------------

        current_ids = torch.cat(
            [current_ids, next_token],
            dim=-1,
        )


        # ------------------------------------------------
        # Task-specific stopping
        # ------------------------------------------------

        if stop_fn is not None:

            current_response = tokenizer.decode(
                response_token_ids,
                skip_special_tokens=True,
            )

            if stop_fn(current_response):
                stop_reason = "task_complete"
                break


        # ------------------------------------------------
        # Standard EOS stopping
        # ------------------------------------------------

        if (
            tokenizer.eos_token_id is not None
            and token_id == tokenizer.eos_token_id
        ):
            stop_reason = "eos"
            break

    if stop_reason is None:
        stop_reason = "max_tokens"


    # ------------------------------------------------
    # 3. Decode generated response
    # ------------------------------------------------

    response = tokenizer.decode(
        response_token_ids,
        skip_special_tokens=True,
    )


    # ------------------------------------------------
    # 4. Return complete rollout record
    # ------------------------------------------------

    return {
        "prompt": question,

        "stop_reason": stop_reason,

        "prompt_length": prompt_length,

        "response": response,

        "response_token_ids": response_token_ids,

        # Distribution actually used during generation.
        "sampling_logprobs": sampling_logprobs,

        # Raw model policy distribution.
        "model_logprobs": model_logprobs,

        "token_entropies": token_entropies,

        "response_length": len(
            response_token_ids
        ),

        "temperature": temperature,

        "top_p": top_p,
    }


@torch.no_grad()
def collect_rollouts(
    model,
    tokenizer,
    question,
    group_size=8,
    max_new_tokens=256,
    temperature=0.8,
    top_p=0.95,
    stop_fn=None,
):
    """
    Generate a group of independent rollouts
    for the same prompt.
    """

    rollouts = []

    for rollout_id in range(group_size):

        rollout = collect_single_rollout(
            model=model,
            tokenizer=tokenizer,
            question=question,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_fn=stop_fn,
        )

        rollout["rollout_id"] = rollout_id

        rollouts.append(
            rollout
        )

    return rollouts