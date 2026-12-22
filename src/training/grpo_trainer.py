import torch

from src.algorithms.grpo import (
    compute_grpo_advantages,
    compute_grpo_loss,
)


def build_model_inputs(
    tokenizer,
    question,
    response,
    device,
):
    """
    Build:
        prompt + fixed response

    and return the response start position.
    """

    messages = [
        {
            "role": "user",
            "content": question,
        }
    ]

    encoded_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    prompt_ids = (
        encoded_prompt["input_ids"]
        .to(device)
    )

    response_ids = tokenizer(
        response,
        add_special_tokens=False,
        return_tensors="pt",
    )["input_ids"].to(device)

    full_ids = torch.cat(
        [
            prompt_ids,
            response_ids,
        ],
        dim=-1,
    )

    return (
        full_ids,
        prompt_ids.shape[-1],
        response_ids.shape[-1],
    )


def get_response_logprobs(
    model,
    full_ids,
    prompt_len,
):
    """
    Differentiable response-token log-probs.

    IMPORTANT:
    Do NOT use torch.no_grad() here.
    """

    outputs = model(
        input_ids=full_ids
    )

    logits = outputs.logits

    # Causal next-token alignment.
    shift_logits = (
        logits[:, :-1, :]
    )

    targets = (
        full_ids[:, 1:]
    )

    log_probs = torch.log_softmax(
        shift_logits,
        dim=-1,
    )

    target_log_probs = torch.gather(
        input=log_probs,
        dim=-1,
        index=targets.unsqueeze(-1),
    ).squeeze(-1)

    # First response token is predicted
    # at prompt_len - 1.
    response_logprobs = (
        target_log_probs[
            :,
            prompt_len - 1:
        ]
    )

    return response_logprobs


def pad_logprob_sequences(
    sequences,
    device,
):
    """
    Pad variable-length log-prob sequences.

    Returns:
        padded_logprobs [G, T_max]
        response_mask   [G, T_max]
    """

    max_len = max(
        sequence.shape[-1]
        for sequence in sequences
    )

    padded = []
    masks = []

    for sequence in sequences:

        sequence = sequence.squeeze(0)

        length = sequence.shape[0]

        pad_length = (
            max_len - length
        )

        if pad_length > 0:

            padding = torch.zeros(
                pad_length,
                dtype=sequence.dtype,
                device=device,
            )

            padded_sequence = torch.cat(
                [
                    sequence,
                    padding,
                ],
                dim=0,
            )

        else:

            padded_sequence = sequence


        mask = torch.cat(
            [
                torch.ones(
                    length,
                    dtype=torch.float32,
                    device=device,
                ),

                torch.zeros(
                    pad_length,
                    dtype=torch.float32,
                    device=device,
                ),
            ],
            dim=0,
        )


        padded.append(
            padded_sequence
        )

        masks.append(
            mask
        )


    return (
        torch.stack(
            padded,
            dim=0,
        ),

        torch.stack(
            masks,
            dim=0,
        ),
    )


@torch.no_grad()
def collect_old_logprobs(
    model,
    tokenizer,
    question,
    responses,
):
    """
    Freeze old-policy token log-probs before
    the optimizer update.
    """

    device = next(
        model.parameters()
    ).device

    sequences = []

    for response in responses:

        (
            full_ids,
            prompt_len,
            _,
        ) = build_model_inputs(
            tokenizer=tokenizer,
            question=question,
            response=response,
            device=device,
        )

        logprobs = (
            get_response_logprobs(
                model=model,
                full_ids=full_ids,
                prompt_len=prompt_len,
            )
        )

        sequences.append(
            logprobs.detach()
        )


    return pad_logprob_sequences(
        sequences,
        device=device,
    )


def compute_new_logprobs(
    model,
    tokenizer,
    question,
    responses,
):
    """
    Compute differentiable log-probs under
    the current policy.
    """

    device = next(
        model.parameters()
    ).device

    sequences = []

    for response in responses:

        (
            full_ids,
            prompt_len,
            _,
        ) = build_model_inputs(
            tokenizer=tokenizer,
            question=question,
            response=response,
            device=device,
        )

        logprobs = (
            get_response_logprobs(
                model=model,
                full_ids=full_ids,
                prompt_len=prompt_len,
            )
        )

        sequences.append(
            logprobs
        )


    return pad_logprob_sequences(
        sequences,
        device=device,
    )


def grpo_training_step(
    model,
    tokenizer,
    optimizer,
    question,
    responses,
    rewards,
    old_logprobs,
    response_mask,
    clip_eps=0.2,
):
    """
    Perform one controlled GRPO optimizer step.
    """

    device = next(
        model.parameters()
    ).device


    rewards_tensor = torch.tensor(
        rewards,
        dtype=torch.float32,
        device=device,
    )


    advantages = (
        compute_grpo_advantages(
            rewards_tensor
        )
    )


    new_logprobs, new_mask = (
        compute_new_logprobs(
            model=model,
            tokenizer=tokenizer,
            question=question,
            responses=responses,
        )
    )


    if not torch.equal(
        response_mask,
        new_mask,
    ):
        raise RuntimeError(
            "Old/new response masks differ."
        )


    loss, diagnostics = (
        compute_grpo_loss(
            new_logprobs=(
                new_logprobs
            ),

            old_logprobs=(
                old_logprobs
            ),

            advantages=(
                advantages
            ),

            response_mask=(
                response_mask
            ),

            clip_eps=clip_eps,
        )
    )


    optimizer.zero_grad(
        set_to_none=True
    )

    if not torch.isfinite(loss):
        raise RuntimeError(
            "GRPO loss became non-finite."
        )

    loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0,
    )

    optimizer.step()
    bad_params = []

    for name, param in model.named_parameters():

        if not torch.isfinite(param).all():
            bad_params.append(name)

    if bad_params:

        raise RuntimeError(
            "Optimizer produced non-finite "
            f"parameters. First: {bad_params[0]}"
        )




    diagnostics[
        "loss"
    ] = loss.item()

    diagnostics[
        "grad_norm"
    ] = float(
        grad_norm.item()
    )

    diagnostics[
        "advantages"
    ] = (
        advantages
        .detach()
        .cpu()
        .tolist()
    )


    return diagnostics