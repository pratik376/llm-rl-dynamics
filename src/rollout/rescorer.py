import torch


@torch.no_grad()
def rescore_response(
    model,
    tokenizer,
    question,
    response_token_ids,
):

    device = next(model.parameters()).device

    # -----------------------------
    # 1. Tokenize prompt
    # -----------------------------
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

    prompt_len = prompt_ids.shape[-1]

    # -----------------------------
    # 2. Response token IDs
    # -----------------------------

    response_ids = torch.tensor(
        response_token_ids,
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    # (1, T_response)


    # -----------------------------
    # 3. Prompt + exact old response
    # -----------------------------

    full_ids = torch.cat(
        [prompt_ids, response_ids],
        dim=-1,
    )

    # (1, P + T)


    # -----------------------------
    # 4. Full-sequence forward
    # -----------------------------

    outputs = model(
        input_ids=full_ids
    )

    logits = outputs.logits

    # (1, P + T, V)


    # -----------------------------
    # 5. Causal shift
    # -----------------------------

    shift_logits = logits[:, :-1, :]
    targets = full_ids[:, 1:]


    # -----------------------------
    # 6. Raw model log-probs
    # -----------------------------

    log_probs = torch.log_softmax(
        shift_logits,
        dim=-1,
    )


    # -----------------------------
    # 7. Gather actual next tokens
    # -----------------------------

    target_log_probs = torch.gather(
        input=log_probs,
        dim=-1,
        index=targets.unsqueeze(-1),
    ).squeeze(-1)

    # (1, P + T - 1)


    # -----------------------------
    # 8. Keep response positions only
    # -----------------------------

    response_log_probs = target_log_probs[
        :,
        prompt_len - 1:
    ]

    # (1, T_response)


    return response_log_probs.squeeze(0)