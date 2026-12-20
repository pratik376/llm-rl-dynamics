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

    # Keep at least the highest-probability token.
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
):

    device = next(model.parameters()).device

    # --------------------------------
    # 1. Tokenize prompt
    # --------------------------------

    encoded = tokenizer(
        question,
        return_tensors="pt",
    )

    prompt_ids = encoded["input_ids"].to(device)

    current_ids = prompt_ids.clone()

    prompt_length = prompt_ids.shape[-1]


    response_token_ids = []

    # Probability under the actual sampling distribution
    sampling_logprobs = []

    # Probability under the raw model distribution
    model_logprobs = []

    token_entropies = []


    # --------------------------------
    # 2. Autoregressive rollout
    # --------------------------------

    for _ in range(max_new_tokens):

        outputs = model(
            input_ids=current_ids
        )

        # (1, current_T, V)
        logits = outputs.logits

        # Distribution for next token
        # (1, V)
        raw_logits = logits[:, -1, :]


        # --------------------------------
        # Raw model probability
        # --------------------------------

        model_log_probs_all = torch.log_softmax(
            raw_logits,
            dim=-1,
        )


        # --------------------------------
        # Sampling distribution
        # --------------------------------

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


        # --------------------------------
        # Entropy of sampling distribution
        # --------------------------------

        # Avoid 0 * -inf from filtered tokens.
        entropy_terms = torch.where(
            sampling_probs > 0,
            sampling_probs * sampling_log_probs_all,
            torch.zeros_like(sampling_probs),
        )

        entropy = -entropy_terms.sum(dim=-1)


        # --------------------------------
        # Sample next token
        # --------------------------------

        next_token = torch.multinomial(
            sampling_probs,
            num_samples=1,
        )

        # shape: (1, 1)


        # --------------------------------
        # Gather probability of sampled token
        # --------------------------------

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


        # --------------------------------
        # Save rollout information
        # --------------------------------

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


        # --------------------------------
        # Append token
        # --------------------------------

        current_ids = torch.cat(
            [current_ids, next_token],
            dim=-1,
        )


        # --------------------------------
        # Stop at EOS
        # --------------------------------

        if token_id == tokenizer.eos_token_id:
            break


    # --------------------------------
    # 3. Decode generated response only
    # --------------------------------

    response = tokenizer.decode(
        response_token_ids,
        skip_special_tokens=True,
    )


    return {
        "prompt": question,

        "prompt_length": prompt_length,

        "response": response,

        "response_token_ids": response_token_ids,

        # Actual distribution used to sample.
        "sampling_logprobs": sampling_logprobs,

        # Raw policy probabilities before temperature/top-p.
        "model_logprobs": model_logprobs,

        "token_entropies": token_entropies,

        "response_length": len(response_token_ids),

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
):

    rollouts = []

    for rollout_id in range(group_size):

        rollout = collect_single_rollout(
            model=model,
            tokenizer=tokenizer,
            question=question,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        rollout["rollout_id"] = rollout_id

        rollouts.append(
            rollout
        )

    return rollouts