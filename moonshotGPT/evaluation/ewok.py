"""Token likelihoods shared by the custom paired-context evaluators."""

import torch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_device(model, device_override=None):
    if device_override is not None:
        return torch.device(device_override)
    try:
        return next(model.parameters()).device
    except StopIteration:
        return device


def resolve_bos_token_id(tokenizer) -> int:
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
        token_id = getattr(tokenizer, attr, None)
        if token_id is not None:
            return int(token_id)
    raise RuntimeError("Tokenizer must define bos_token_id, eos_token_id, or pad_token_id.")


def per_token_log_likelihood(model, tokenizer, input_texts, device=None):
    device = _resolve_device(model, device)
    inputs = tokenizer(input_texts, add_special_tokens=False, return_tensors="pt", padding=True)
    input_ids = inputs.input_ids.to(device)
    attn_mask = inputs.attention_mask.to(device)

    batch_size = input_ids.shape[0]
    bos_token_id = resolve_bos_token_id(tokenizer)
    bos_tensor = torch.full((batch_size, 1), bos_token_id, device=device, dtype=input_ids.dtype)
    input_ids = torch.cat([bos_tensor, input_ids], dim=1)

    ones_tensor = torch.ones((batch_size, 1), device=device, dtype=attn_mask.dtype)
    attn_mask = torch.cat([ones_tensor, attn_mask], dim=1)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attn_mask)
        logits = getattr(outputs, "logits", outputs["logits"])

    logits = logits[:, :-1, :]
    log_probs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
    input_ids = input_ids[:, 1:]
    token_logprobs = log_probs.gather(dim=-1, index=input_ids.unsqueeze(-1)).squeeze(-1)
    return token_logprobs, inputs.attention_mask


def per_token_unconditional_log_likelihood(model, tokenizer, texts, device=None, batch_size=8):
    """Score text from the evaluator BOS token without a context."""
    all_results = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        batch_log_probs, batch_attn_masks = per_token_log_likelihood(model, tokenizer, batch_texts, device)

        for j in range(len(batch_texts)):
            valid_length = batch_attn_masks[j].sum().item()
            all_results.append(batch_log_probs[j, :valid_length])

    return all_results


def per_token_conditional_log_likelihood(model, tokenizer, contexts, targets, device=None, batch_size=8):
    device = _resolve_device(model, device)
    all_results = []

    for i in range(0, len(contexts), batch_size):
        batch_contexts = contexts[i : i + batch_size]
        batch_targets = targets[i : i + batch_size]
        batch_texts = [c + " " + t for c, t in zip(batch_contexts, batch_targets)]
        batch_context_lengths = [len(tokenizer.encode(c, add_special_tokens=False)) for c in batch_contexts]
        batch_log_probs, batch_attn_masks = per_token_log_likelihood(model, tokenizer, batch_texts, device)

        for j in range(len(batch_contexts)):
            start_idx = batch_context_lengths[j]
            valid_length = batch_attn_masks[j].sum().item()
            row_result = batch_log_probs[j, start_idx:valid_length]
            all_results.append(row_result)

    return all_results
