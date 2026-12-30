"""Local prompt scoring helpers used by the everyday spatial baseline."""
from typing import Any, Sequence

import torch


def _render_statement_prompt(
    *,
    template_text: str,
    context_text: str,
    statement_text: str,
) -> str:
    rendered = str(template_text)
    replacements = {
        "{{Ci}}": str(context_text),
        "{{context}}": str(context_text),
        "{{Tj}}": str(statement_text),
        "{{statement}}": str(statement_text),
    }
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)
    return rendered


def _resolve_device(model: Any, device_override: str | torch.device | None = None) -> torch.device:
    if device_override is not None:
        return torch.device(device_override)
    try:
        return next(model.parameters()).device
    except Exception:
        return torch.device("cpu")


def _resolve_bos_token_id(tokenizer: Any) -> int:
    for attr in ("bos_token_id", "eos_token_id", "pad_token_id"):
        token_id = getattr(tokenizer, attr, None)
        if token_id is not None:
            return int(token_id)
    raise RuntimeError(
        "Tokenizer must define bos_token_id, eos_token_id, or pad_token_id for prompted EWoK evaluation."
    )


def _conditional_target_token_logps(
    model: Any,
    tokenizer: Any,
    *,
    prefixes: Sequence[str],
    targets: Sequence[str],
    answer_separator: str,
    batch_size: int,
    device: str | torch.device | None = None,
) -> list[torch.Tensor]:
    device = _resolve_device(model, device_override=device)
    if len(prefixes) != len(targets):
        raise ValueError("prefixes and targets must have the same length.")

    all_results: list[torch.Tensor] = []
    for start in range(0, len(prefixes), int(batch_size)):
        batch_prefixes = list(prefixes[start : start + int(batch_size)])
        batch_targets = list(targets[start : start + int(batch_size)])

        prefix_id_rows = [
            tokenizer.encode(str(prefix), add_special_tokens=False)
            for prefix in batch_prefixes
        ]
        target_id_rows = [
            tokenizer.encode(f"{answer_separator}{target}", add_special_tokens=False)
            for target in batch_targets
        ]
        if any(len(ids) == 0 for ids in target_id_rows):
            raise ValueError("At least one scored target encoded to zero tokens.")

        bos_token_id = _resolve_bos_token_id(tokenizer)
        pad_token_id = getattr(tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(tokenizer, "eos_token_id", None)
        if pad_token_id is None:
            pad_token_id = bos_token_id

        sequence_rows = [
            [bos_token_id] + list(prefix_ids) + list(target_ids)
            for prefix_ids, target_ids in zip(prefix_id_rows, target_id_rows)
        ]
        target_spans = [
            (len(prefix_ids), len(prefix_ids) + len(target_ids))
            for prefix_ids, target_ids in zip(prefix_id_rows, target_id_rows)
        ]
        max_length = max(len(ids) for ids in sequence_rows)
        padded_rows = [
            ids + [int(pad_token_id)] * (max_length - len(ids))
            for ids in sequence_rows
        ]
        attention_rows = [
            [1] * len(ids) + [0] * (max_length - len(ids))
            for ids in sequence_rows
        ]
        input_ids = torch.tensor(padded_rows, dtype=torch.long, device=device)
        attention_mask = torch.tensor(attention_rows, dtype=torch.long, device=device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]

        logits = logits[:, :-1, :]
        log_probs = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
        shifted_input_ids = input_ids[:, 1:]
        token_logprobs = log_probs.gather(
            dim=-1,
            index=shifted_input_ids.unsqueeze(-1),
        ).squeeze(-1)

        for row_idx, (target_start, target_end) in enumerate(target_spans):
            all_results.append(
                token_logprobs[row_idx, target_start:target_end].detach().cpu()
            )
    return all_results
