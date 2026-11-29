"""Train GPT-style models from either raw token streams or exact BOS packed rows."""

from dataclasses import asdict
import hashlib
import json
import os, random, math, inspect, subprocess, sys
from datetime import datetime, timedelta
from contextlib import nullcontext

import torch
import numpy as np
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None
from tqdm import tqdm
import time

import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import AutoModelForCausalLM

from torch.optim import AdamW

from transformers import AutoTokenizer

from accelerate.utils import DataLoaderConfiguration, InitProcessGroupKwargs
from accelerate import Accelerator

# Allow running from locations where the repo root is not already on sys.path.
_THIS_DIR = os.path.abspath(os.path.dirname(__file__))
_PROTO_ROOT = os.path.dirname(_THIS_DIR)
_RESEARCH_ROOT = os.path.dirname(_PROTO_ROOT)
_REPO_ROOT = os.path.dirname(_RESEARCH_ROOT)
PLOT_STEP_METRICS_SCRIPT = os.path.join(_REPO_ROOT, "plot_step_metrics.py")
ANALYZE_RANK_OVERLAP_SCRIPT = os.path.join(_REPO_ROOT, "analyze_rank_overlap.py")
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

try:
    from research.bos_aligned_proto.training.config import (
        DEFAULT_EXPERIMENTS_DIR,
        TrainConfig,
        parse_args,
    )
except ImportError:
    from config import DEFAULT_EXPERIMENTS_DIR, TrainConfig, parse_args

try:
    from research.bos_aligned_proto.training.liger import apply_liger_kernel_if_requested
except ImportError:
    from liger import apply_liger_kernel_if_requested

try:
    from research.bos_aligned_proto.training.nextlat import NextLatPredictor, nextlat_loss
except ImportError:
    from nextlat import NextLatPredictor, nextlat_loss

try:
    from research.bos_aligned_proto.evaluation.ewok import (
        evaluate,
        ewok_df as EWOK_DF,
    )
except ImportError:
    from evaluation.ewok import (
        evaluate,
        ewok_df as EWOK_DF,
    )

from shard_loader import make_dataloader as make_stream_dataloader

try:
    from research.bos_aligned_proto.pipeline.bos_row_loader import (
        make_bos_row_dataloader,
    )
except ImportError:
    from ..pipeline.bos_row_loader import (
        make_bos_row_dataloader,
    )

try:
    from research.bos_aligned_proto.pipeline.bos_packed_index import (
        PACKED_INDEX_FORMAT,
        fingerprint_packed_index_artifact,
        fingerprint_source_shards,
        make_bos_packed_index_dataloader,
    )
except ImportError:
    from ..pipeline.bos_packed_index import (
        PACKED_INDEX_FORMAT,
        fingerprint_packed_index_artifact,
        fingerprint_source_shards,
        make_bos_packed_index_dataloader,
    )

try:
    from research.bos_aligned_proto.evaluation.ewok_category import (
        build_ewok_row_category_lookup,
    )
except ImportError:
    from ..evaluation.ewok_category import (
        build_ewok_row_category_lookup,
    )

try:
    from research.bos_aligned_proto.evaluation import hellaswag as hellaswag_eval
except Exception:
    try:
        from evaluation import hellaswag as hellaswag_eval
    except Exception:
        hellaswag_eval = None

try:
    from research.bos_aligned_proto.evaluation import core as core_eval
except Exception:
    try:
        from evaluation import core as core_eval
    except Exception:
        core_eval = None

try:
    from evaluation.runner import (
        run_core_eval_step,
        run_ewok_eval_step,
        run_final_ewok_eval_main_process,
        run_hellaswag_eval_step,
        run_parallel_validation,
    )
except Exception:
    run_core_eval_step = None
    run_ewok_eval_step = None
    run_final_ewok_eval_main_process = None
    run_hellaswag_eval_step = None
    run_parallel_validation = None

try:
    from research.bos_aligned_proto.training.checkpoints import (
        load_existing_step_metrics,
        load_trainer_state,
        resolve_resume_paths,
        save_trainer_state,
        validate_ckpt_model_config_alignment,
    )
except ImportError:
    from checkpoints import (
        load_existing_step_metrics,
        load_trainer_state,
        resolve_resume_paths,
        save_trainer_state,
        validate_ckpt_model_config_alignment,
    )

try:
    from research.bos_aligned_proto.training.eval_hooks import (
        refresh_ewok_analysis_plots,
        release_eval_memory,
    )
except ImportError:
    from eval_hooks import refresh_ewok_analysis_plots, release_eval_memory

try:
    from research.bos_aligned_proto.training.reporting import (
        append_jsonl,
        atomic_write_json,
        load_json,
        save_metrics,
        to_jsonable,
    )
except ImportError:
    from reporting import append_jsonl, atomic_write_json, load_json, save_metrics, to_jsonable

from training_utils.resume_trim import (
    derive_resume_skip_microsteps,
    fast_forward_iterator_data_only,
    trim_run_logs_after_step,
    validate_replay_compatibility,
)
from training_utils.rho1 import (
    Rho1Config,
    Rho1GapOptStepAccumulator,
    Rho1OptStepAccumulator,
    Rho1RefLossLoader,
    compute_rho1_batch_result,
    validate_rho_ref_loss_alignment,
)
from training_utils.model_config import (
    build_causal_lm_config,
    normalize_model_arch,
)
from training_utils.document_attention import (
    ATTENTION_MODES,
    attention_forward_kwargs,
    configure_attention,
    validate_attention_resume,
)
from training_utils.muon_polar_express import (
    MuonWithAuxAdamPE,
    build_muon_pe_param_groups,
)
from training_utils.debug_parity import (
    DebugParityConfig,
    StepDebugRecord,
    cache_debug_batches,
    compute_update_norm_l2,
    finalize_debug_outputs,
    maybe_snapshot_parameters,
    replay_cached_batches_with_index,
    resolve_debug_paths,
    summarize_batch,
    write_debug_manifest,
    write_step_debug_record,
    yield_batches_with_index,
)
from training_utils.tokenizer_metadata import (
    effective_tokenizer_vocab_size,
    resolve_model_vocab_size,
    resolve_tokenizer_name_or_path,
    tokenizers_match,
)


# -----------------------------
# Repro + env

def set_all_seeds(seed_value: int):
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    np.random.seed(seed_value)
    random.seed(seed_value)


def _resolve_mixed_precision(requested: str) -> str:
    if requested != "bf16":
        return requested
    if not torch.cuda.is_available():
        return "no"
    if not torch.cuda.is_bf16_supported():
        return "fp16"
    return "bf16"


RHO_GAP_DIAGNOSTICS_EVERY_STEPS = 10


# -----------------------------
# Norms + LR

def get_current_lr(optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def get_llmc_lr(
    step: int,
    learning_rate: float,
    warmup_iters: int,
    num_iterations: int,
    learning_rate_decay_frac: float,
) -> float:
    min_lr = learning_rate * learning_rate_decay_frac
    if warmup_iters > 0 and step < warmup_iters:
        return learning_rate * (step + 1) / warmup_iters
    if step > num_iterations:
        return min_lr
    if num_iterations <= warmup_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / (num_iterations - warmup_iters)
    decay_ratio = min(max(decay_ratio, 0.0), 1.0)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def build_llmc_style_optimizer(
    model: torch.nn.Module,
    learning_rate: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    device: torch.device,
    allow_fused: bool = True,
    nextlat_predictor: torch.nn.Module | None = None,
    nextlat_learning_rate: float = 4e-4,
):
    param_dict = {pn: p for pn, p in model.named_parameters() if p.requires_grad}
    decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": weight_decay, "base_lr": learning_rate},
        {"params": nodecay_params, "weight_decay": 0.0, "base_lr": learning_rate},
    ]
    if nextlat_predictor is not None:
        extra_decay = [p for p in nextlat_predictor.parameters() if p.requires_grad and p.ndim >= 2]
        extra_nodecay = [p for p in nextlat_predictor.parameters() if p.requires_grad and p.ndim < 2]
        optim_groups.extend([
            {"params": extra_decay, "weight_decay": weight_decay,
             "lr": nextlat_learning_rate, "base_lr": nextlat_learning_rate},
            {"params": extra_nodecay, "weight_decay": 0.0,
             "lr": nextlat_learning_rate, "base_lr": nextlat_learning_rate},
        ])

    fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
    use_fused = fused_available and device.type == "cuda" and allow_fused
    optimizer_kwargs = {"fused": use_fused} if fused_available else {}

    optimizer = AdamW(
        optim_groups,
        lr=learning_rate,
        betas=(beta1, beta2),
        eps=1e-8,
        **optimizer_kwargs,
    )
    return optimizer, len(decay_params), len(nodecay_params), use_fused


def build_muon_pe_optimizer(
    model: torch.nn.Module,
    learning_rate: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    muon_lr: float,
    muon_momentum: float,
    muon_weight_decay: float,
    muon_ns_steps: int,
    muon_nesterov: bool,
    muon_split_qkv: bool,
    muon_batch_updates: bool,
    nextlat_predictor: torch.nn.Module | None = None,
    nextlat_learning_rate: float = 4e-4,
):
    groups = build_muon_pe_param_groups(
        model,
        aux_lr=learning_rate,
        aux_weight_decay=weight_decay,
        aux_betas=(beta1, beta2),
        muon_lr=muon_lr,
        muon_weight_decay=muon_weight_decay,
        muon_momentum=muon_momentum,
        muon_ns_steps=muon_ns_steps,
        muon_nesterov=muon_nesterov,
        split_qkv=muon_split_qkv,
    )
    if nextlat_predictor is not None:
        for decay in (True, False):
            params = [p for p in nextlat_predictor.parameters()
                      if p.requires_grad and (p.ndim >= 2) == decay]
            groups.param_groups.append({
                "params": params, "use_muon": False,
                "lr": nextlat_learning_rate, "base_lr": nextlat_learning_rate,
                "betas": (beta1, beta2), "eps": 1e-8,
                "weight_decay": weight_decay if decay else 0.0,
            })
    optimizer = MuonWithAuxAdamPE(
        groups.param_groups,
        qkv_split_dims=groups.qkv_split_dims,
        batch_muon_updates=bool(muon_batch_updates),
    )
    return optimizer, groups.muon_tensors, groups.aux_tensors, groups.qkv_split_tensors


@torch.no_grad()
def global_param_norm_l2(model) -> float:
    tot = 0.0
    for p in model.parameters():
        if p is None:
            continue
        v = p.detach()
        tot += float(v.float().pow(2).sum().item())
    return float(tot ** 0.5)


@torch.no_grad()
def global_grad_norm_l2(model) -> float:
    tot = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        tot += float(g.float().pow(2).sum().item())
    return float(tot ** 0.5)


def _flatten_meta(meta_obj):
    """Return a list[dict] from meta which might be dict, list of dict, etc."""
    out = []
    if meta_obj is None:
        return out
    if isinstance(meta_obj, dict):
        return [meta_obj]
    if isinstance(meta_obj, (list, tuple)):
        for x in meta_obj:
            out.extend(_flatten_meta(x))
    return out


def _count_tokens_in_bin(path: str) -> int:
    nbytes = os.path.getsize(path)
    if nbytes % 2 != 0:
        raise ValueError(f"Token shard has odd byte size: {path}")
    return nbytes // 2


def _build_stream_global_offset_map(data_dir: str, split: str) -> dict[str, int]:
    offsets: dict[str, int] = {}
    running = 0
    for name in sorted(os.listdir(data_dir)):
        if not (name.startswith(f"{split}_") and name.endswith(".bin")):
            continue
        shard_path = os.path.abspath(os.path.join(data_dir, name))
        offsets[shard_path] = running
        offsets[name] = running
        running += _count_tokens_in_bin(shard_path)
    return offsets


def _build_packed_global_offset_map(data_dir: str, split: str) -> dict[str, int]:
    meta_path = os.path.join(data_dir, "meta.json")
    virtual_shards_path = os.path.join(data_dir, f"{split}.virtual_shards.jsonl")
    if not os.path.exists(meta_path) or not os.path.exists(virtual_shards_path):
        return {}
    meta = load_json(meta_path)
    row_tokens = int(meta.get("row_tokens", 0) or 0)
    if row_tokens <= 0:
        return {}

    offsets: dict[str, int] = {}
    with open(virtual_shards_path, "r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            payload = json.loads(text)
            shard_path = os.path.abspath(str(payload["shard_path"]))
            shard_base = int(payload.get("row_start", 0)) * row_tokens
            offsets[shard_path] = shard_base
            offsets[os.path.basename(shard_path)] = shard_base
    return offsets


def _build_debug_global_offset_map(data_dir: str, split: str, loader_kind: str) -> dict[str, int]:
    if loader_kind in {"stream", "bos_row"}:
        return _build_stream_global_offset_map(data_dir=data_dir, split=split)
    if loader_kind == "bos_packed_index":
        return _build_packed_global_offset_map(data_dir=data_dir, split=split)
    return {}


def _optional_int(value):
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if torch.is_tensor(value):
        if value.numel() != 1:
            return None
        return int(value.item())
    try:
        return int(value)
    except Exception:
        return None


def _sample_offset_info(
    *,
    meta,
    sample_in_batch: int,
    seq_len: int,
    global_offset_map: dict[str, int],
) -> dict[str, int | str | None]:
    if not isinstance(meta, dict):
        return {
            "shard_idx": None,
            "shard_path": None,
            "local_start_offset": None,
            "local_end_offset": None,
            "global_start_offset": None,
            "global_end_offset": None,
            "worker_id": None,
            "num_workers": None,
        }

    shard_idx = _optional_int(meta.get("shard_idx"))
    shard_path = meta.get("shard_path")
    if shard_path is not None:
        shard_path = str(shard_path)

    row_tokens = _optional_int(meta.get("row_tokens"))
    base_start = _optional_int(meta.get("start"))
    worker_id = _optional_int(meta.get("worker_id"))
    num_workers = _optional_int(meta.get("num_workers"))

    if row_tokens is not None:
        sample_spacing = int(row_tokens)
        sample_span = int(row_tokens)
    else:
        sample_spacing = int(seq_len)
        sample_span = int(seq_len + 1)

    local_start = None
    local_end = None
    if base_start is not None:
        local_start = int(base_start + sample_in_batch * sample_spacing)
        local_end = int(local_start + sample_span)

    global_start = None
    global_end = None
    if shard_path is not None and local_start is not None:
        shard_key = os.path.abspath(shard_path)
        shard_base = global_offset_map.get(shard_key)
        if shard_base is None:
            shard_base = global_offset_map.get(shard_path)
        if shard_base is None:
            shard_base = global_offset_map.get(os.path.basename(shard_path))
        if shard_base is not None:
            global_start = int(shard_base + local_start)
            global_end = int(global_start + sample_span)

    return {
        "shard_idx": shard_idx,
        "shard_path": shard_path,
        "local_start_offset": local_start,
        "local_end_offset": local_end,
        "global_start_offset": global_start,
        "global_end_offset": global_end,
        "worker_id": worker_id,
        "num_workers": num_workers,
    }


def _write_debug_batch_trace(
    *,
    handle,
    input_ids,
    labels,
    meta,
    loader_kind: str,
    rank: int,
    world_size: int,
    global_step: int,
    micro_step: int,
    grad_accum_steps: int,
    seq_len: int,
    sample_index_start: int,
    global_offset_map: dict[str, int],
) -> int:
    if handle is None:
        return int(sample_index_start)
    if not torch.is_tensor(input_ids) or not torch.is_tensor(labels):
        return int(sample_index_start)

    input_np = input_ids.detach().cpu().numpy()
    label_np = labels.detach().cpu().numpy()
    if input_np.ndim != 2 or label_np.ndim != 2:
        return int(sample_index_start)

    next_index = int(sample_index_start)
    micro_step_in_step = int(micro_step % max(1, grad_accum_steps))

    for sample_in_batch in range(int(input_np.shape[0])):
        full_window = np.concatenate(
            [
                np.asarray(input_np[sample_in_batch], dtype=np.int64),
                np.asarray(label_np[sample_in_batch, -1:], dtype=np.int64),
            ],
            axis=0,
        )
        offset_info = _sample_offset_info(
            meta=meta if isinstance(meta, dict) else None,
            sample_in_batch=sample_in_batch,
            seq_len=seq_len,
            global_offset_map=global_offset_map,
        )
        record = {
            "type": "data_trace",
            "loader_kind": str(loader_kind),
            "rank": int(rank),
            "world_size": int(world_size),
            "global_step": int(global_step),
            "micro_step": int(micro_step),
            "micro_step_in_step": int(micro_step_in_step),
            "batch_index": int(micro_step),
            "sample_index": int(next_index),
            "batch_position": int(sample_in_batch),
            "sample_in_batch": int(sample_in_batch),
            "sequence_length": int(full_window.size),
            "input_length": int(input_np.shape[1]),
            "sha1": hashlib.sha1(np.asarray(full_window, dtype=np.int64).tobytes()).hexdigest(),
            **offset_info,
        }
        handle.write(json.dumps(record) + "\n")
        next_index += 1

    return int(next_index)

def _has_stream_shards(path: str) -> bool:
    """Best-effort check for raw token stream shards."""
    if not os.path.isdir(path):
        return False
    try:
        entries = os.listdir(path)
    except OSError:
        return False
    return any(name.startswith("train_") and name.endswith(".bin") for name in entries)


def _has_packed_index(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    meta_path = os.path.join(path, "meta.json")
    if not os.path.exists(meta_path):
        return False
    try:
        meta = load_json(meta_path)
    except Exception:
        return False
    return meta.get("format") == PACKED_INDEX_FORMAT


def _resolve_data_dir(path: str, *, loader_kind: str) -> str:
    """Resolve stream or packed-index artifacts from common repo-relative locations."""
    requested = os.path.expanduser(path)
    predicate = _has_packed_index if loader_kind == "bos_packed_index" else _has_stream_shards
    for candidate in (
        requested,
        os.path.join(_PROTO_ROOT, requested),
        os.path.join(_REPO_ROOT, requested),
        os.path.join(_REPO_ROOT, "data", requested),
    ):
        if predicate(candidate):
            return os.path.abspath(candidate)
    return requested


def _resolve_optional_source_data_dir(path: str) -> str:
    requested = os.path.expanduser(path)
    for candidate in (
        requested,
        os.path.join(_PROTO_ROOT, requested),
        os.path.join(_REPO_ROOT, requested),
        os.path.join(_REPO_ROOT, "data", requested),
    ):
        if _has_stream_shards(candidate):
            return os.path.abspath(candidate)
    return requested


def _resolve_tokenizer_artifact_dir(
    *,
    loader_kind: str,
    data_dir: str,
    source_data_dir: str,
) -> str:
    if loader_kind in {"stream", "bos_row"}:
        return data_dir
    if loader_kind == "bos_packed_index":
        if source_data_dir:
            return source_data_dir
        raise ValueError(
            "Could not resolve tokenizer metadata for loader_kind='bos_packed_index'. "
            "Pass --source_data_dir pointing at the raw token shard directory, or use a packed-index artifact "
            "whose source_data_dir still resolves on this machine."
        )
    raise ValueError(f"Unsupported loader_kind={loader_kind!r}.")


def _resolve_training_tokenizer(
    *,
    loader_kind: str,
    data_dir: str,
    source_data_dir: str,
    tokenizer_name_or_path: str = "",
):
    tokenizer_artifact_dir = _resolve_tokenizer_artifact_dir(
        loader_kind=loader_kind,
        data_dir=data_dir,
        source_data_dir=source_data_dir,
    )
    spec = resolve_tokenizer_name_or_path(
        tokenizer_artifact_dir,
        tokenizer_name_or_path,
        explicit_arg_name="--tokenizer_name_or_path",
        consumer_name="BOS training",
    )
    tokenizer = AutoTokenizer.from_pretrained(spec.name_or_path, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError(
            f"Resolved tokenizer {spec.name_or_path!r} does not define eos_token_id/pad_token_id required for training."
        )
    return tokenizer_artifact_dir, spec.name_or_path, tokenizer


def _validate_ckpt_tokenizer_alignment(ckpt_dir: str, tokenizer) -> None:
    try:
        ckpt_tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, use_fast=True)
    except Exception as exc:
        raise RuntimeError(
            f"Checkpoint tokenizer could not be loaded from {ckpt_dir}. "
            "When --init_from_ckpt is used, the checkpoint tokenizer must be present and match the dataset tokenizer."
        ) from exc
    ckpt_tokenizer.pad_token = ckpt_tokenizer.eos_token
    if not tokenizers_match(ckpt_tokenizer, tokenizer):
        raise ValueError(
            "Checkpoint tokenizer does not match the artifact tokenizer.\n"
            f"checkpoint: {ckpt_dir}\n"
            f"artifact tokenizer: {tokenizer.name_or_path}"
        )


def _should_save_rho_warmup_checkpoint(
    *,
    rho_enabled: bool,
    rho_warmup_steps: int,
    opt_step: int,
) -> bool:
    return bool(rho_enabled and rho_warmup_steps > 0 and int(opt_step) == int(rho_warmup_steps))


# -----------------------------
# Main

def main(cfg: TrainConfig) -> None:
    invocation_args = sys.argv[1:]
    loader_kind = str(cfg.loader_kind).strip()
    seed = cfg.seed
    mixed_precision = str(cfg.mixed_precision).strip()
    micro_batch_size = cfg.micro_batch_size
    total_batch_tokens = cfg.total_batch_tokens
    max_train_steps = cfg.max_train_steps
    data_dir = cfg.data_dir
    source_data_dir = str(cfg.source_data_dir).strip()
    tokenizer_name_or_path = str(cfg.tokenizer_name_or_path).strip()
    experiments_dir = cfg.experiments_dir
    seq_len = cfg.seq_len
    vocab_size = cfg.vocab_size
    model_arch = normalize_model_arch(cfg.model_arch)
    n_embd = cfg.n_embd
    n_head = cfg.n_head
    n_layer = cfg.n_layer
    llama_intermediate_size = cfg.llama_intermediate_size
    llama_num_key_value_heads = cfg.llama_num_key_value_heads
    llama_tie_word_embeddings = cfg.llama_tie_word_embeddings
    qwen_intermediate_size = cfg.qwen_intermediate_size
    qwen_num_key_value_heads = cfg.qwen_num_key_value_heads
    qwen_head_dim = cfg.qwen_head_dim
    qwen_tie_word_embeddings = cfg.qwen_tie_word_embeddings
    rope_theta = cfg.rope_theta
    use_liger_kernel = bool(cfg.use_liger_kernel)
    attention_mode = str(cfg.attention_mode)
    num_workers = cfg.num_workers
    shuffle_blocks = cfg.shuffle_blocks
    grad_clip = cfg.grad_clip
    learning_rate = cfg.learning_rate
    warmup_iters = cfg.warmup_iters
    learning_rate_decay_frac = cfg.learning_rate_decay_frac
    optimizer_name = str(cfg.optimizer).strip()
    weight_decay = cfg.weight_decay
    beta1 = cfg.beta1
    beta2 = cfg.beta2
    muon_lr = cfg.muon_lr
    muon_momentum = cfg.muon_momentum
    muon_weight_decay = cfg.muon_weight_decay
    muon_ns_steps = cfg.muon_ns_steps
    muon_nesterov = bool(cfg.muon_nesterov)
    muon_split_qkv = bool(cfg.muon_split_qkv)
    muon_batch_updates = bool(cfg.muon_batch_updates)
    nextlat_weight = float(cfg.nextlat_weight)
    nextlat_learning_rate = float(cfg.nextlat_learning_rate)
    nextlat_mlp_hidden_size = int(cfg.nextlat_mlp_hidden_size)
    nextlat_enabled = nextlat_weight > 0.0
    eval_every = cfg.eval_every
    hellaswag_every = cfg.hellaswag_every
    hellaswag_batch_size = cfg.hellaswag_batch_size
    hellaswag_max_examples = cfg.hellaswag_max_examples
    hellaswag_dataset = cfg.hellaswag_dataset
    hellaswag_dataset_config = cfg.hellaswag_dataset_config
    hellaswag_split = cfg.hellaswag_split
    hellaswag_local_files_only = cfg.hellaswag_local_files_only
    core_every = cfg.core_every
    core_max_per_task = cfg.core_max_per_task
    core_bundle_dir = cfg.core_bundle_dir
    core_local_files_only = cfg.core_local_files_only
    ewok_every = cfg.ewok_every
    ewok_batch_size = cfg.ewok_batch_size
    ewok_reductions = str(cfg.ewok_reductions)
    save_every = cfg.save_every
    save_final_checkpoint = bool(cfg.save_final_checkpoint)
    exposure_every = cfg.exposure_every
    debug_trace_data = bool(cfg.debug_trace_data)
    debug_trace_steps = int(cfg.debug_trace_steps)
    debug_trace_output_dir = str(cfg.debug_trace_output_dir).strip()
    debug_train_parity = bool(cfg.debug_train_parity)
    debug_overfit_batches = int(cfg.debug_overfit_batches)
    debug_train_output_dir = str(cfg.debug_train_output_dir).strip()
    debug_compare_to = str(cfg.debug_compare_to).strip()
    debug_compute_update_norm = bool(cfg.debug_compute_update_norm)
    debug_disable_fused_adamw = bool(cfg.debug_disable_fused_adamw)
    profile_optimizer_steps = bool(cfg.profile_optimizer_steps)
    push_to_hub = cfg.push_to_hub
    skip_final_ewok = cfg.skip_final_ewok
    include_ewok_sum_plots = cfg.include_ewok_sum_plots
    init_from_ckpt = str(cfg.init_from_ckpt).strip()
    resume_from_run = str(cfg.resume_from_run).strip()
    rho_ref_loss_dir = str(cfg.rho_ref_loss_dir).strip()
    rho_keep_frac = float(cfg.rho_keep_frac)
    rho_warmup_steps = int(cfg.rho_warmup_steps)
    rho_mode = str(cfg.rho_mode).strip()
    rho_ref_loss_cap = float(cfg.rho_ref_loss_cap)
    rho_granularity = str(cfg.rho_granularity).strip()

    if loader_kind not in {"stream", "bos_row", "bos_packed_index"}:
        raise ValueError(f"Unsupported loader_kind={loader_kind!r}.")
    if optimizer_name not in {"adamw", "muon_pe"}:
        raise ValueError(f"Unsupported optimizer={optimizer_name!r}.")
    if use_liger_kernel and model_arch not in {"llama", "qwen3"}:
        raise ValueError("--use_liger_kernel is only supported for --model_arch llama or qwen3.")
    if attention_mode not in ATTENTION_MODES:
        raise ValueError(f"Unsupported attention_mode={attention_mode!r}.")
    if attention_mode != "sdpa" and model_arch != "qwen3":
        raise ValueError("Native varlen attention currently requires --model_arch qwen3.")
    if muon_ns_steps <= 0:
        raise ValueError(f"--muon_ns_steps must be > 0, got {muon_ns_steps}.")
    if nextlat_weight < 0 or nextlat_learning_rate <= 0 or nextlat_mlp_hidden_size <= 0:
        raise ValueError("NextLat weight must be non-negative, and learning rate/MLP width positive.")

    rho_config = Rho1Config(
        ref_loss_dir=rho_ref_loss_dir,
        keep_frac=rho_keep_frac,
        warmup_steps=rho_warmup_steps,
        mode=rho_mode,
        ref_loss_cap=rho_ref_loss_cap,
        granularity=rho_granularity,
    )
    rho_config.validate()
    rho_enabled = rho_config.enabled
    if nextlat_enabled and rho_enabled:
        raise ValueError("NextLat with rho masking is not defined; disable one objective.")
    if rho_enabled and loader_kind not in {"stream", "bos_row"}:
        raise ValueError(
            "Rho-1 masking is only supported for loader_kind in {'stream','bos_row'}. "
            "The bos_packed_index loader does not have a defined ref-loss alignment."
        )

    if init_from_ckpt and resume_from_run:
        raise ValueError("Use only one of --init_from_ckpt or --resume_from_run, not both.")
    if init_from_ckpt and not os.path.isdir(init_from_ckpt):
        raise FileNotFoundError(f"--init_from_ckpt not found: {init_from_ckpt}")
    if debug_trace_data and debug_trace_steps <= 0:
        raise ValueError("--debug_trace_steps must be > 0 when --debug_trace_data is enabled.")
    if debug_overfit_batches < 0:
        raise ValueError(f"--debug_overfit_batches must be >= 0, got {debug_overfit_batches}")

    debug_cfg = DebugParityConfig(
        enabled=bool(
            debug_train_parity
            or debug_overfit_batches > 0
            or bool(debug_train_output_dir)
            or bool(debug_compare_to)
            or bool(debug_compute_update_norm)
            or bool(debug_disable_fused_adamw)
        ),
        overfit_batches=debug_overfit_batches,
        output_dir=debug_train_output_dir,
        compare_to=(os.path.abspath(debug_compare_to) if debug_compare_to else ""),
        compute_update_norm=debug_compute_update_norm,
        disable_fused_adamw=debug_disable_fused_adamw,
    )
    if debug_cfg.compare_to and not os.path.isfile(debug_cfg.compare_to):
        raise FileNotFoundError(f"--debug_compare_to not found: {debug_cfg.compare_to}")

    set_all_seeds(seed)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    effective_mixed_precision = _resolve_mixed_precision(mixed_precision)

    data_dir = _resolve_data_dir(data_dir, loader_kind=loader_kind)
    if source_data_dir:
        source_data_dir = _resolve_optional_source_data_dir(source_data_dir)
    artifact_fingerprint = ""
    source_shards_fingerprint = ""
    packing_algo = None
    row_tokens = seq_len + 1
    virtual_shard_rows = None
    if loader_kind == "stream":
        source_shards_fingerprint = fingerprint_source_shards(data_dir)
    elif loader_kind == "bos_row":
        source_shards_fingerprint = fingerprint_source_shards(data_dir)
    elif loader_kind == "bos_packed_index":
        packed_index_meta = load_json(os.path.join(data_dir, "meta.json"))
        artifact_fingerprint = fingerprint_packed_index_artifact(data_dir)
        if not source_data_dir:
            source_data_dir = packed_index_meta.get("source_data_dir", "")
            if source_data_dir:
                source_data_dir = _resolve_optional_source_data_dir(source_data_dir)
        if source_data_dir:
            source_shards_fingerprint = fingerprint_source_shards(source_data_dir)
        packing_algo = packed_index_meta.get("packing_algo")
        row_tokens = int(packed_index_meta.get("row_tokens", seq_len + 1))
        virtual_shard_rows = packed_index_meta.get("virtual_shard_rows", packed_index_meta.get("shard_rows"))

    tokenizer_artifact_dir, tokenizer_source, tokenizer = _resolve_training_tokenizer(
        loader_kind=loader_kind,
        data_dir=data_dir,
        source_data_dir=source_data_dir,
        tokenizer_name_or_path=tokenizer_name_or_path,
    )
    tokenizer_vocab_size = effective_tokenizer_vocab_size(tokenizer)
    vocab_size = resolve_model_vocab_size(vocab_size, tokenizer_vocab_size)
    EOS_ID = tokenizer.pad_token_id
    # Bug fix: GPT-2-tokenized streams use token 50256 as real BOS/EOS data.
    # Passing that id as a Llama/Qwen3 pad_token_id makes nn.Embedding treat row
    # 50256 as padding_idx, zeroing a real token embedding and triggering NaN
    # gradients. The 4GPU gas5 smoke with pad_token_id=None was finite at
    # step 1 (loss 11.0478), so RoPE-family stream training keeps no model
    # padding index. GPT-2 keeps the tokenizer pad/eos convention.
    model_pad_token_id = None if model_arch in {"llama", "qwen3"} else EOS_ID

    # [FIX 1] Initialize Accelerator FIRST so we know the real world_size
    dataloader_config = DataLoaderConfiguration(dispatch_batches=False, split_batches=False)
    distributed_timeout_minutes = float(
        os.environ.get("DISTRIBUTED_TIMEOUT_MINUTES", "0") or 0
    )
    accelerator_kwargs_handlers = []
    if distributed_timeout_minutes > 0:
        accelerator_kwargs_handlers.append(
            InitProcessGroupKwargs(
                timeout=timedelta(minutes=distributed_timeout_minutes),
            )
        )
    accelerator = Accelerator(
        dataloader_config=dataloader_config,
        mixed_precision=effective_mixed_precision,
        kwargs_handlers=accelerator_kwargs_handlers,
        # We will set gradient_accumulation_steps manually below after calculation
    )
    device = accelerator.device
    world_size = accelerator.num_processes
    if attention_mode != "sdpa" and (device.type != "cuda" or effective_mixed_precision == "no"):
        raise ValueError("Native varlen attention requires CUDA with BF16/FP16 mixed precision.")
    document_bos_token_id = tokenizer.bos_token_id
    if attention_mode != "sdpa":
        if document_bos_token_id is None:
            raise ValueError("Document attention requires a tokenizer BOS marker.")
        artifact_meta = load_json(os.path.join(data_dir, "meta.json"))
        recorded_bos = artifact_meta.get("bos_token_id")
        if recorded_bos is not None and int(recorded_bos) != int(document_bos_token_id):
            raise ValueError("Artifact and tokenizer BOS markers disagree.")

    if rho_enabled:
        checked_shards = validate_rho_ref_loss_alignment(
            data_dir=data_dir,
            ref_loss_dir=rho_ref_loss_dir,
            seq_len=seq_len,
            micro_batch_size=micro_batch_size,
            split="train",
        )
        if accelerator.is_local_main_process:
            print(
                f"rho preflight validation passed: checked {checked_shards} train shards "
                f"(seq_len={seq_len}, micro_batch_size={micro_batch_size})."
            )

    # [FIX 1] Calculate grad_accum_steps using the authoritative world_size
    tokens_per_microstep_global = world_size * micro_batch_size * seq_len
    if tokens_per_microstep_global <= 0:
        raise ValueError("Bad micro_batch_size/seq_len/world_size.")

    grad_accum_steps = max(1, math.ceil(total_batch_tokens / tokens_per_microstep_global))

    # Update accelerator with the calculated steps
    accelerator.gradient_accumulation_steps = grad_accum_steps

    effective_total_tokens = grad_accum_steps * tokens_per_microstep_global
    effective_global_batch_seqs = grad_accum_steps * micro_batch_size * world_size
    per_gpu_tokens_per_opt_step = grad_accum_steps * micro_batch_size * seq_len

    resume_mode = bool(resume_from_run)
    resume_run_dir = ""
    resume_ckpt_dir = ""
    resume_step_hint = 0
    resume_state = {}
    if resume_mode:
        resume_run_dir, resume_ckpt_dir, resume_step_hint = resolve_resume_paths(resume_from_run)
        resume_state = load_trainer_state(resume_ckpt_dir)
        validate_attention_resume(resume_state, attention_mode)
        saved_nextlat = resume_state.get("nextlat")
        saved_head = os.path.isfile(os.path.join(resume_ckpt_dir, "nextlat_predictor.pt"))
        if saved_head != nextlat_enabled:
            raise ValueError("Resume NextLat setting does not match the checkpoint predictor state.")
        if nextlat_enabled and saved_nextlat != {
            "weight": nextlat_weight,
            "learning_rate": nextlat_learning_rate,
            "mlp_hidden_size": nextlat_mlp_hidden_size,
        }:
            raise ValueError("Resume NextLat configuration does not match the checkpoint.")
        out_dir = resume_run_dir
    else:
        if loader_kind == "stream":
            loader_tag = "stream"
        elif loader_kind == "bos_row":
            loader_tag = "bosrow"
        else:
            loader_tag = "bospackedindex"
        run_name = (
            f"babygpt_fineweb_{loader_tag}_mbs{micro_batch_size}_T{seq_len}_"
            f"{'' if model_arch == 'gpt2' else model_arch + '_'}"
            f"d{n_embd}_h{n_head}_L{n_layer}_"
            f"tok{total_batch_tokens}_efftok{effective_total_tokens}_"
            f"ws{world_size}_gas{grad_accum_steps}_seed{seed}_"
            f"steps{max_train_steps}"
        )
        if rho_enabled:
            run_name += rho_config.run_name_suffix()
        if nextlat_enabled:
            run_name += f"_nextlat_h1_w{nextlat_weight:g}_lr{nextlat_learning_rate:g}_d{nextlat_mlp_hidden_size}"
        if attention_mode != "sdpa":
            run_name += f"_{attention_mode}"
        out_dir = os.path.join(experiments_dir, run_name)

    model_init_ckpt_dir = ""
    if resume_mode:
        model_init_ckpt_dir = resume_ckpt_dir
    elif init_from_ckpt:
        model_init_ckpt_dir = os.path.abspath(init_from_ckpt)

    if model_init_ckpt_dir:
        validate_ckpt_model_config_alignment(
            ckpt_dir=model_init_ckpt_dir,
            model_arch=model_arch,
            seq_len=seq_len,
            vocab_size=vocab_size,
            n_embd=n_embd,
            n_head=n_head,
            n_layer=n_layer,
            llama_intermediate_size=llama_intermediate_size,
            llama_num_key_value_heads=llama_num_key_value_heads,
            qwen_intermediate_size=qwen_intermediate_size,
            qwen_num_key_value_heads=qwen_num_key_value_heads,
            qwen_head_dim=qwen_head_dim,
        )
        _validate_ckpt_tokenizer_alignment(model_init_ckpt_dir, tokenizer)
    if debug_cfg.enabled and debug_cfg.overfit_batches > 0 and resume_mode:
        raise ValueError("Tiny-overfit replay mode does not support --resume_from_run.")
    analysis_plot_dir = os.path.join(out_dir, "plots_from_step_metrics")

    if accelerator.is_main_process:
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(analysis_plot_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    rank_id = accelerator.process_index
    debug_paths = resolve_debug_paths(
        out_dir=out_dir,
        output_dir_override=debug_cfg.output_dir,
        rank=rank_id,
    )
    if debug_cfg.enabled and accelerator.is_main_process:
        os.makedirs(debug_paths.root_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    # Logs
    exposures_dir = os.path.join(out_dir, "exposures")
    if exposure_every > 0 and accelerator.is_main_process:
        os.makedirs(exposures_dir, exist_ok=True)
    debug_trace_dir = (
        os.path.abspath(debug_trace_output_dir)
        if debug_trace_output_dir
        else os.path.join(out_dir, "debug_data_traces", f"from_step{int(resume_step_hint):07d}")
    )
    if debug_trace_data and accelerator.is_main_process:
        os.makedirs(debug_trace_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    exposure_path = os.path.join(exposures_dir, f"exposures_rank{rank_id:04d}.jsonl")
    debug_trace_path = os.path.join(debug_trace_dir, f"data_trace_rank{rank_id:04d}.jsonl")
    debug_trace_summary_path = os.path.join(debug_trace_dir, "overlap_summary.txt")
    scalars_path = os.path.join(out_dir, "scalars.jsonl")
    ewok_items_path = os.path.join(out_dir, "ewok_items.jsonl")
    hellaswag_metrics_path = os.path.join(out_dir, "hellaswag_metrics.jsonl")
    core_metrics_path = os.path.join(out_dir, "core_metrics.jsonl")
    metrics_path = os.path.join(out_dir, "step_metrics.json")
    run_config_path = os.path.join(out_dir, "run_config.json")
    debug_jsonl_path = debug_paths.jsonl_path
    if debug_cfg.enabled and os.path.exists(debug_jsonl_path):
        os.remove(debug_jsonl_path)

    if accelerator.is_main_process:
        if resume_mode:
            append_jsonl(
                os.path.join(out_dir, "resume_history.jsonl"),
                {
                    "timestamp": datetime.now().isoformat(),
                    "resume_from_run": resume_run_dir,
                    "resume_ckpt_dir": resume_ckpt_dir,
                    "resume_step_hint": int(resume_step_hint),
                    "invocation_args": invocation_args,
                },
            )
        elif not os.path.exists(run_config_path):
            atomic_write_json(
                run_config_path,
                {
                    "created_at": datetime.now().isoformat(),
                    "script": os.path.abspath(__file__),
                    "config": to_jsonable(asdict(cfg)),
                    "args": invocation_args,
                },
            )
        if debug_trace_data:
            atomic_write_json(
                os.path.join(debug_trace_dir, "trace_manifest.json"),
                {
                    "created_at": datetime.now().isoformat(),
                    "trace_dir": debug_trace_dir,
                    "trace_glob": "data_trace_rank*.jsonl",
                    "debug_trace_steps": int(debug_trace_steps),
                    "loader_kind": str(loader_kind),
                    "world_size": int(accelerator.num_processes),
                    "data_dir": os.path.abspath(data_dir),
                    "source_data_dir": (os.path.abspath(source_data_dir) if source_data_dir else None),
                },
            )

    min_lr = learning_rate * learning_rate_decay_frac
    lr_step0 = get_llmc_lr(
        step=0,
        learning_rate=learning_rate,
        warmup_iters=warmup_iters,
        num_iterations=max_train_steps,
        learning_rate_decay_frac=learning_rate_decay_frac,
    )
    lr_warmup_end = get_llmc_lr(
        step=max(warmup_iters - 1, 0),
        learning_rate=learning_rate,
        warmup_iters=warmup_iters,
        num_iterations=max_train_steps,
        learning_rate_decay_frac=learning_rate_decay_frac,
    )
    lr_final = get_llmc_lr(
        step=max_train_steps,
        learning_rate=learning_rate,
        warmup_iters=warmup_iters,
        num_iterations=max_train_steps,
        learning_rate_decay_frac=learning_rate_decay_frac,
    )

    if accelerator.is_local_main_process:
        if resume_mode:
            print(f"resume_from_run             = {resume_run_dir}")
            print(f"resume_ckpt_dir             = {resume_ckpt_dir}")
            print(f"resume_step_hint            = {resume_step_hint}")
        elif model_init_ckpt_dir:
            print(f"init_from_ckpt              = {model_init_ckpt_dir}")
        print("---- Batch math ----")
        print(f"attention_mode              = {attention_mode}")
        print("# Global token/accounting settings used to derive optimizer-step batch size.")
        print(f"world_size (processes)      = {world_size}")
        print(f"micro_batch_size (per GPU)  = {micro_batch_size}")
        print(f"seq_len                     = {seq_len}")
        print(f"requested total_batch_tokens= {total_batch_tokens}")
        print(f"tokens per microstep global = {tokens_per_microstep_global}")
        print(f"grad_accum_steps            = {grad_accum_steps}")
        print(f"effective total tokens/opt  = {effective_total_tokens}")
        print(f"effective global batch seqs = {effective_global_batch_seqs}")
        print(f"per-GPU tokens/opt step     = {per_gpu_tokens_per_opt_step}")
        print("---- LR schedule ----")
        print("# Schedule: linear warmup to peak LR, then cosine decay to min LR.")
        print(f"learning_rate (peak/max)    = {learning_rate}")
        print(f"warmup_iters                = {warmup_iters}")
        print(f"learning_rate_decay_frac    = {learning_rate_decay_frac}")
        print(f"min_lr (peak * decay_frac)  = {min_lr}")
        print(f"lr@step0                    = {lr_step0}")
        print(f"lr@warmup_end               = {lr_warmup_end}")
        print(f"lr@final_step               = {lr_final}")
        print(f"optimizer                   = {optimizer_name}")
        if nextlat_enabled:
            print(f"nextlat one-step weight      = {nextlat_weight:g}")
            print(f"nextlat predictor peak LR    = {nextlat_learning_rate:g}")
            print(f"nextlat predictor MLP width  = {nextlat_mlp_hidden_size}")
        if optimizer_name == "muon_pe":
            print(f"muon_lr                     = {muon_lr}")
            print(f"muon_momentum               = {muon_momentum}")
            print(f"muon_weight_decay           = {muon_weight_decay}")
            print(f"muon_ns_steps               = {muon_ns_steps}")
            print(f"muon_nesterov               = {muon_nesterov}")
            print(f"muon_split_qkv              = {muon_split_qkv}")
            print(f"muon_batch_updates          = {muon_batch_updates}")
        print("--------------------")
        print(f"loader_kind                 = {loader_kind}")
        print(f"mixed_precision requested   = {mixed_precision}")
        print(f"mixed_precision effective   = {effective_mixed_precision}")
        print(
            "distributed timeout (min)   = "
            f"{distributed_timeout_minutes if distributed_timeout_minutes > 0 else 'default'}"
        )
        print(f"data_dir                    = {data_dir}")
        if source_data_dir:
            print(f"source_data_dir             = {source_data_dir}")
        print(f"tokenizer_artifact_dir      = {tokenizer_artifact_dir}")
        print(f"tokenizer source            = {tokenizer_source}")
        print(f"model_arch                  = {model_arch}")
        print(f"use_liger_kernel            = {use_liger_kernel}")
        print(f"resolved vocab_size         = {vocab_size}")
        if model_arch in {"llama", "qwen3"}:
            print(f"model_pad_token_id          = <none>")
        if rho_enabled:
            print(f"rho_ref_loss_dir            = {rho_ref_loss_dir}")
            print(f"rho_mode                    = {rho_mode}")
            print(f"rho_granularity             = {rho_granularity}")
            print(f"rho_keep_frac               = {rho_keep_frac}")
            print(f"rho_warmup_steps            = {rho_warmup_steps}")
            print(f"rho_ref_loss_cap            = {rho_ref_loss_cap}")
        print(f"out_dir = {out_dir}")
        print("---- Eval settings ----")
        print("# Interval settings are in optimizer steps; 0 disables that recurring action.")
        print(f"eval_every (val loss)       = {eval_every}")
        print(f"hellaswag_every             = {hellaswag_every}")
        print(f"hellaswag_batch_size        = {hellaswag_batch_size}")
        print(f"hellaswag_max_examples      = {hellaswag_max_examples}")
        print(f"hellaswag_dataset           = {hellaswag_dataset}")
        print(f"hellaswag_dataset_config    = {hellaswag_dataset_config}")
        print(f"hellaswag_split             = {hellaswag_split}")
        print(f"hellaswag_local_files_only  = {hellaswag_local_files_only}")
        print(f"core_every                  = {core_every}")
        print(f"core_max_per_task           = {core_max_per_task}")
        print(f"core_bundle_dir             = {core_bundle_dir or '<default>'}")
        print(f"core_local_files_only       = {core_local_files_only}")
        print(f"ewok_every                  = {ewok_every}")
        print(f"ewok_batch_size             = {ewok_batch_size}")
        print(f"save_every                  = {save_every}")
        print(f"save_final_checkpoint       = {save_final_checkpoint}")
        print(f"exposure_every              = {exposure_every}")
        print(f"profile_optimizer_steps     = {profile_optimizer_steps}")
        print(f"debug_trace_data            = {debug_trace_data}")
        print(f"debug_trace_steps           = {debug_trace_steps}")
        if debug_trace_data:
            print(f"debug_trace_dir             = {debug_trace_dir}")
        if debug_cfg.enabled:
            print("---- Debug parity ----")
            print(f"debug mode                  = {debug_cfg.mode}")
            print(f"debug_overfit_batches       = {debug_cfg.overfit_batches}")
            print(f"debug_compute_update_norm   = {debug_cfg.compute_update_norm}")
            print(f"debug_disable_fused_adamw   = {debug_cfg.disable_fused_adamw}")
            print(f"debug_output_dir            = {debug_paths.root_dir}")
            print(f"debug_compare_to            = {debug_cfg.compare_to or '<none>'}")
            print("----------------------")
        print(f"skip_final_ewok             = {skip_final_ewok}")
        print(f"include_ewok_sum_plots      = {include_ewok_sum_plots}")
        print(f"ewok_reductions             = {ewok_reductions}")

    # Tokenizer
    if vocab_size > tokenizer_vocab_size and accelerator.is_local_main_process:
        print(
            f"[warn] vocab_size={vocab_size} > tokenizer vocab={tokenizer_vocab_size}; "
            "training loss will use tokenizer vocab only (llm.c-style)."
        )
    if n_embd <= 0:
        raise ValueError(f"n_embd must be > 0, got {n_embd}")
    if n_head <= 0:
        raise ValueError(f"n_head must be > 0, got {n_head}")
    if n_layer <= 0:
        raise ValueError(f"n_layer must be > 0, got {n_layer}")
    if n_embd % n_head != 0:
        raise ValueError(f"n_embd must be divisible by n_head, got n_embd={n_embd}, n_head={n_head}")
    if model_arch == "llama":
        if int(llama_intermediate_size) < 0:
            raise ValueError(f"llama_intermediate_size must be >= 0, got {llama_intermediate_size}")
        if int(llama_num_key_value_heads) < 0:
            raise ValueError(f"llama_num_key_value_heads must be >= 0, got {llama_num_key_value_heads}")
        if float(rope_theta) <= 0:
            raise ValueError(f"rope_theta must be > 0, got {rope_theta}")
    if model_arch == "qwen3":
        if int(qwen_intermediate_size) < 0:
            raise ValueError(f"qwen_intermediate_size must be >= 0, got {qwen_intermediate_size}")
        if int(qwen_num_key_value_heads) < 0:
            raise ValueError(f"qwen_num_key_value_heads must be >= 0, got {qwen_num_key_value_heads}")
        if int(qwen_head_dim) < 0:
            raise ValueError(f"qwen_head_dim must be >= 0, got {qwen_head_dim}")
        if float(rope_theta) <= 0:
            raise ValueError(f"rope_theta must be > 0, got {rope_theta}")
    loss_vocab_size = tokenizer_vocab_size
    can_probe_generate = (vocab_size == tokenizer_vocab_size)

    # Dataloaders
    if loader_kind == "stream":
        train_loader = make_stream_dataloader(
            data_dir=data_dir,
            split="train",
            batch_size=micro_batch_size,
            seq_len=seq_len,
            shuffle_blocks=shuffle_blocks,
            seed=seed,
            num_workers=num_workers,
            max_blocks=None,
            shard_by_rank=True,
            return_meta=True,
        )
        val_loader = make_stream_dataloader(
            data_dir=data_dir,
            split="val",
            batch_size=micro_batch_size,
            seq_len=seq_len,
            shuffle_blocks=False,
            seed=seed,
            num_workers=max(0, min(num_workers, 2)),
            max_blocks=None,
            shard_by_rank=False,
        )
    elif loader_kind == "bos_row":
        train_loader = make_bos_row_dataloader(
            data_dir=data_dir,
            split="train",
            batch_size=micro_batch_size,
            seq_len=seq_len,
            shuffle_blocks=shuffle_blocks,
            seed=seed,
            num_workers=num_workers,
            max_blocks=None,
            shard_by_rank=True,
            return_meta=True,
        )
        val_loader = make_bos_row_dataloader(
            data_dir=data_dir,
            split="val",
            batch_size=micro_batch_size,
            seq_len=seq_len,
            shuffle_blocks=False,
            seed=seed,
            num_workers=max(0, min(num_workers, 2)),
            max_blocks=None,
            shard_by_rank=False,
            return_meta=False,
        )
    elif loader_kind == "bos_packed_index":
        train_loader = make_bos_packed_index_dataloader(
            data_dir=data_dir,
            split="train",
            batch_size=micro_batch_size,
            seq_len=seq_len,
            shuffle_blocks=shuffle_blocks,
            seed=seed,
            num_workers=num_workers,
            max_blocks=None,
            shard_by_rank=True,
            return_meta=True,
            source_data_dir=(source_data_dir or None),
        )
        val_loader = make_bos_packed_index_dataloader(
            data_dir=data_dir,
            split="val",
            batch_size=micro_batch_size,
            seq_len=seq_len,
            shuffle_blocks=False,
            seed=seed,
            num_workers=max(0, min(num_workers, 2)),
            max_blocks=None,
            shard_by_rank=False,
            return_meta=False,
            source_data_dir=(source_data_dir or None),
        )
    else:
        raise ValueError(f"Unsupported loader_kind={loader_kind!r}.")

    # Model
    liger_kernel_applied = apply_liger_kernel_if_requested(
        use_liger_kernel=use_liger_kernel,
        model_arch=model_arch,
    )
    if model_init_ckpt_dir:
        model = AutoModelForCausalLM.from_pretrained(
            model_init_ckpt_dir,
            attn_implementation="sdpa",
        )
    else:
        config = build_causal_lm_config(
            model_arch=model_arch,
            vocab_size=vocab_size,
            bos_token_id=EOS_ID,
            eos_token_id=EOS_ID,
            pad_token_id=model_pad_token_id,
            seq_len=seq_len,
            n_embd=n_embd,
            n_head=n_head,
            n_layer=n_layer,
            llama_intermediate_size=llama_intermediate_size,
            llama_num_key_value_heads=llama_num_key_value_heads,
            llama_tie_word_embeddings=llama_tie_word_embeddings,
            qwen_intermediate_size=qwen_intermediate_size,
            qwen_num_key_value_heads=qwen_num_key_value_heads,
            qwen_head_dim=qwen_head_dim,
            qwen_tie_word_embeddings=qwen_tie_word_embeddings,
            rope_theta=rope_theta,
        )
        model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    model.config.use_cache = False
    configure_attention(model, attention_mode)
    nextlat_predictor = None
    if nextlat_enabled:
        embedding = model.get_input_embeddings()
        nextlat_predictor = NextLatPredictor(
            hidden_size=int(embedding.embedding_dim),
            mlp_hidden_size=nextlat_mlp_hidden_size,
        )
        if resume_mode:
            predictor_path = os.path.join(resume_ckpt_dir, "nextlat_predictor.pt")
            nextlat_predictor.load_state_dict(torch.load(predictor_path, map_location="cpu", weights_only=True))

    if accelerator.is_local_main_process:
        if model_init_ckpt_dir:
            print(f"model init source            = {model_init_ckpt_dir}")
        if use_liger_kernel:
            print(f"liger_kernel_applied        = {liger_kernel_applied}")
        print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer (llm.c-style AdamW baseline, or Muon for hidden matrices + aux AdamW)
    muon_qkv_split_tensors = 0
    if optimizer_name == "adamw":
        optimizer, n_decay, n_nodecay, use_fused = build_llmc_style_optimizer(
            model=model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            beta1=beta1,
            beta2=beta2,
            device=device,
            allow_fused=not debug_cfg.disable_fused_adamw,
            nextlat_predictor=nextlat_predictor,
            nextlat_learning_rate=nextlat_learning_rate,
        )
    elif optimizer_name == "muon_pe":
        optimizer, n_decay, n_nodecay, muon_qkv_split_tensors = build_muon_pe_optimizer(
            model=model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            beta1=beta1,
            beta2=beta2,
            muon_lr=muon_lr,
            muon_momentum=muon_momentum,
            muon_weight_decay=muon_weight_decay,
            muon_ns_steps=muon_ns_steps,
            muon_nesterov=muon_nesterov,
            muon_split_qkv=muon_split_qkv,
            muon_batch_updates=muon_batch_updates,
            nextlat_predictor=nextlat_predictor,
            nextlat_learning_rate=nextlat_learning_rate,
        )
        use_fused = False
    else:
        raise ValueError(f"Unsupported optimizer={optimizer_name!r}.")
    optimizer.zero_grad(set_to_none=True)

    if accelerator.is_local_main_process:
        if optimizer_name == "adamw":
            print(f"Optimizer decayed tensors: {n_decay}, non-decayed tensors: {n_nodecay}")
            print(f"Using fused AdamW: {use_fused}")
        else:
            print(f"Muon hidden matrix tensors: {n_decay}, auxiliary AdamW tensors: {n_nodecay}")
            print(f"Muon split-QKV tensors: {muon_qkv_split_tensors}")
            print(f"Muon batch same-shape updates: {muon_batch_updates}")

    if nextlat_predictor is None:
        model, optimizer = accelerator.prepare(model, optimizer)
    else:
        model, nextlat_predictor, optimizer = accelerator.prepare(model, nextlat_predictor, optimizer)
    nextlat_input_embeddings = (
        accelerator.unwrap_model(model).get_input_embeddings() if nextlat_predictor is not None else None
    )
    nextlat_special_ids = tuple(sorted({int(token_id) for token_id in (
        tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id
    ) if token_id is not None}))
    resume_opt_step = 0
    resume_tokens_seen_local_total = 0
    resume_skip_microsteps = 0
    resume_trim_summary = None
    replay_check = None
    if resume_mode:
        def _state_int(name: str, fallback: int):
            if name not in resume_state:
                return int(fallback)
            return int(resume_state.get(name))

        resume_opt_step = _state_int("opt_step", resume_step_hint)
        resume_tokens_seen_local_total = _state_int("tokens_seen_local_total", 0)
        current_replay_cfg = {
            "loader_kind": str(loader_kind),
            "seed": int(seed),
            "micro_batch_size": int(micro_batch_size),
            "seq_len": int(seq_len),
            "grad_accum_steps": int(grad_accum_steps),
            "shuffle_blocks": bool(shuffle_blocks),
            "num_workers": int(num_workers),
            "world_size": int(world_size),
            "llama_model_pad_token_id": (
                None if model_arch in {"llama", "qwen3"} else int(model_pad_token_id)
            ),
            "data_dir": os.path.abspath(data_dir),
            "source_data_dir": (os.path.abspath(source_data_dir) if source_data_dir else None),
            "source_shards_fingerprint": (str(source_shards_fingerprint) if source_shards_fingerprint else None),
            "packed_index_fingerprint": (str(artifact_fingerprint) if artifact_fingerprint else None),
            "packing_algo": (str(packing_algo) if packing_algo else None),
            "row_tokens": int(row_tokens),
            "virtual_shard_rows": (None if virtual_shard_rows is None else int(virtual_shard_rows)),
        }
        replay_check = validate_replay_compatibility(
            current_cfg=current_replay_cfg,
            trainer_state=resume_state,
            strict=True,
            fail_on_missing=False,
        )
        if accelerator.is_local_main_process:
            for msg in replay_check.get("warnings", []):
                print(f"[resume][warn] {msg}")

        if resume_opt_step < 0:
            raise ValueError(f"Invalid opt_step in trainer state: {resume_opt_step}")
        if resume_opt_step >= max_train_steps:
            raise ValueError(
                f"Checkpoint opt_step={resume_opt_step} is already >= max_train_steps={max_train_steps}."
            )
        resume_skip_microsteps = derive_resume_skip_microsteps(
            trainer_state=resume_state,
            resume_opt_step=resume_opt_step,
            grad_accum_steps=grad_accum_steps,
        )

        opt_state_path = os.path.join(resume_ckpt_dir, "optimizer.pt")
        if not os.path.exists(opt_state_path):
            raise FileNotFoundError(
                f"Resume requested but optimizer state is missing: {opt_state_path}\n"
                "Expected checkpoints saved by this script (which include optimizer.pt). "
                "If you only want weight initialization, use --init_from_ckpt instead."
            )
        accelerator.wait_for_everyone()
        opt_state = torch.load(opt_state_path, map_location="cpu")
        optimizer.load_state_dict(opt_state)
        del opt_state
        optimizer.zero_grad(set_to_none=True)
        accelerator.wait_for_everyone()
        if accelerator.is_local_main_process:
            print(f"Loaded optimizer state from {opt_state_path}")
            print(
                f"Resuming at optimizer step {resume_opt_step} "
                f"(tokens_seen_local_total={resume_tokens_seen_local_total}, "
                f"micro_steps_seen={resume_skip_microsteps})"
            )
        if accelerator.is_main_process:
            resume_trim_summary = trim_run_logs_after_step(
                run_dir=out_dir,
                max_step=resume_opt_step,
                include_exposure_logs=True,
                create_backup=True,
            )
        accelerator.wait_for_everyone()
        if accelerator.is_main_process and resume_trim_summary is not None:
            print(
                f"Resume preflight trim complete: removed "
                f"{int(resume_trim_summary.get('total_removed', 0))} records "
                f"with step > {resume_opt_step}."
            )

    # Plot buffers
    train_loss_history = []
    val_loss_history = []

    # EWoK/step metrics JSON (list)
    step_metrics = load_existing_step_metrics(metrics_path) if resume_mode else []
    if accelerator.is_local_main_process and resume_mode:
        print(f"Loaded {len(step_metrics)} existing step_metrics entries from {metrics_path}")
    hellaswag_ds = None
    hellaswag_max_seq_len = None
    hellaswag_disabled = False
    core_disabled = False
    ewok_category_columns = ("TargetDiff", "ContextDiff", "ContextType")
    ewok_row_category_lookup = build_ewok_row_category_lookup(EWOK_DF, ewok_category_columns)

    def save_plot():
        if not accelerator.is_main_process:
            return
        if plt is None:
            return
        if not train_loss_history and not val_loss_history:
            return
        plt.figure(figsize=(10, 6))
        if train_loss_history:
            tx, ty = zip(*train_loss_history)
            plt.plot(tx, ty, label="Train Loss", alpha=0.3)
        if val_loss_history:
            vx, vy = zip(*val_loss_history)
            plt.plot(vx, vy, label="Val Loss", linewidth=2, color="red", marker="o")
        plt.xlabel("Optimizer steps")
        plt.ylabel("Loss")
        plt.title("Training Progress")
        plt.legend()
        plt.grid(True)
        plot_path = os.path.join(out_dir, "loss_curve.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Saved loss plot to {plot_path}")

    def save_checkpoint(tag: str, step: int):
        # Keep all ranks in lock-step around checkpoint I/O. Without the
        # trailing rendezvous, non-main ranks can resume training and enqueue
        # the next DDP/NCCL collective while rank 0 is still writing the
        # checkpoint to disk.
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            ckpt_dir = os.path.join(out_dir, f"ckpt_{tag}_step{step:07d}")
            os.makedirs(ckpt_dir, exist_ok=True)
            accelerator.unwrap_model(model).save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            if nextlat_predictor is not None:
                torch.save(
                    accelerator.unwrap_model(nextlat_predictor).state_dict(),
                    os.path.join(ckpt_dir, "nextlat_predictor.pt"),
                )
            torch.save(optimizer.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))
            save_trainer_state(
                ckpt_dir,
                {
                    "timestamp": datetime.now().isoformat(),
                    "checkpoint_tag": str(tag),
                    "opt_step": int(step),
                    "loader_kind": str(loader_kind),
                    "attention_mode": attention_mode,
                    "tokens_seen_local_total": int(tokens_seen_local_total),
                    "micro_batch_size": int(micro_batch_size),
                    "seq_len": int(seq_len),
                    "row_tokens": int(row_tokens),
                    "grad_accum_steps": int(grad_accum_steps),
                    "micro_steps_seen": int(step) * int(grad_accum_steps),
                    "effective_total_tokens": int(effective_total_tokens),
                    "seed": int(seed),
                    "shuffle_blocks": bool(shuffle_blocks),
                    "num_workers": int(num_workers),
                    "world_size": int(world_size),
                    "llama_model_pad_token_id": (
                        None if model_arch in {"llama", "qwen3"} else int(model_pad_token_id)
                    ),
                    "data_dir": os.path.abspath(data_dir),
                    "source_data_dir": (os.path.abspath(source_data_dir) if source_data_dir else None),
                    "source_shards_fingerprint": (str(source_shards_fingerprint) if source_shards_fingerprint else None),
                    "packed_index_fingerprint": (str(artifact_fingerprint) if artifact_fingerprint else None),
                    "packing_algo": (str(packing_algo) if packing_algo else None),
                    "virtual_shard_rows": (None if virtual_shard_rows is None else int(virtual_shard_rows)),
                    "nextlat": ({
                        "weight": nextlat_weight,
                        "learning_rate": nextlat_learning_rate,
                        "mlp_hidden_size": nextlat_mlp_hidden_size,
                    } if nextlat_predictor is not None else None),
                },
            )
            print(f"Saved checkpoint to {ckpt_dir}/")
        accelerator.wait_for_everyone()

    debug_trace_global_offset_map = {}
    debug_trace_handle = None
    debug_trace_samples_written = 0
    if debug_trace_data:
        debug_trace_global_offset_map = _build_debug_global_offset_map(
            data_dir=data_dir,
            split="train",
            loader_kind=loader_kind,
        )
        debug_trace_handle = open(debug_trace_path, "w", encoding="utf-8", buffering=1)

    # Training loop
    model.train()
    autocast_ctx = accelerator.autocast if hasattr(accelerator, "autocast") else nullcontext
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    total_loss_sum = 0.0
    total_tokens = 0
    win_loss_sum = 0.0
    win_tokens = 0

    opt_step = int(resume_opt_step)
    micro_steps_total = max_train_steps * grad_accum_steps
    start_micro_step = int(resume_skip_microsteps) if resume_mode else 0
    if start_micro_step < 0:
        raise ValueError(f"Invalid start_micro_step={start_micro_step} (must be >= 0).")
    if start_micro_step > int(micro_steps_total):
        raise ValueError(
            f"Resume micro_steps_seen={start_micro_step} exceeds total micro-steps "
            f"for this run ({micro_steps_total})."
        )

    debug_cached_batches = []
    debug_cached_batch_summaries = []
    if debug_cfg.enabled and debug_cfg.overfit_batches > 0:
        debug_cached_batches, debug_cached_batch_summaries = cache_debug_batches(
            train_loader,
            debug_cfg.overfit_batches,
        )
        train_iter = replay_cached_batches_with_index(debug_cached_batches)
    else:
        train_iter = yield_batches_with_index(train_loader)
    resume_fast_forward_stats = None
    if resume_mode and start_micro_step > 0:
        resume_fast_forward_stats = fast_forward_iterator_data_only(
            iterator=train_iter,
            skip_count=start_micro_step,
            report_every_s=5.0,
            is_main=accelerator.is_local_main_process,
        )
        if int(resume_fast_forward_stats.get("actual_skipped", 0)) != int(start_micro_step):
            raise RuntimeError(
                f"Resume dataloader fast-forward skipped "
                f"{resume_fast_forward_stats.get('actual_skipped')} micro-steps, "
                f"expected {start_micro_step}."
            )
        if bool(resume_fast_forward_stats.get("exhausted", False)):
            raise RuntimeError(
                "Resume dataloader fast-forward exhausted iterator early. "
                "Replay state cannot be reconstructed safely."
            )

    if debug_cfg.enabled and accelerator.is_main_process:
        write_debug_manifest(
            paths=debug_paths,
            config=debug_cfg,
            manifest={
                "script_name": "research.bos_aligned_proto.training.trainer",
                "rank_log_glob": "train_debug_rank*.jsonl",
                "world_size": int(world_size),
                "loader_kind": str(loader_kind),
                "data_dir": os.path.abspath(data_dir),
                "source_data_dir": (os.path.abspath(source_data_dir) if source_data_dir else None),
                "resume_mode": bool(resume_mode),
                "resume_step_hint": int(resume_step_hint),
                "grad_accum_steps": int(grad_accum_steps),
                "tokens_per_opt_step_global": int(effective_total_tokens),
                "optimizer": str(optimizer_name),
                "optimizer_use_fused": bool(use_fused),
                "compare_to": (debug_cfg.compare_to or None),
                "cached_batch_summaries_rank0": debug_cached_batch_summaries,
            },
        )

    pbar = tqdm(
        train_iter,
        total=micro_steps_total,
        initial=start_micro_step,
        desc=f"Train (micro={micro_steps_total}, opt={max_train_steps})",
        disable=not accelerator.is_local_main_process,
    )

    # Throughput + exposure counters
    REPORT_EVERY_S = 5.0
    tokens_seen_local_recent = int(resume_tokens_seen_local_total)
    last_report_tokens_local = int(resume_tokens_seen_local_total)
    last_report_t = time.perf_counter()

    tokens_seen_local_total = int(resume_tokens_seen_local_total)  # cumulative on this rank
    if accelerator.is_local_main_process and resume_mode:
        if resume_fast_forward_stats is not None:
            print(
                f"[resume] dataloader replay aligned by skipping "
                f"{int(resume_fast_forward_stats.get('actual_skipped', 0))} micro-steps."
            )
        else:
            print("[resume] dataloader replay aligned with zero micro-step skip.")

    # SDPA backend preference (Flash -> Efficient -> Math)
    sdpa_backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]

    VAL_BATCH_LIMIT = 50
    LOG_EVERY = 200  # optimizer steps

    # Buffer meta per optimizer step (i.e., across grad_accum microsteps)
    micro_meta_buf = []
    ref_loss_loader = Rho1RefLossLoader(rho_ref_loss_dir) if rho_enabled else None

    # Keep last step scalars around so ewok records can include them
    last_lr = None
    last_grad_norm = None
    last_param_norm = None
    last_train_loss = None
    last_train_loss_micro = None
    last_rho_keep_frac = None
    last_rho_kept_tokens = None
    last_rho_keep_seq_frac = None
    last_rho_kept_sequences = None
    last_rho_ref_loss_mean = None
    last_rho_gap_delta_mean_all = None
    last_rho_gap_delta_median_all = None
    last_rho_gap_delta_p90_all = None
    last_rho_gap_delta_pos_frac_all = None
    last_rho_gap_delta_pos_mean_all = None
    last_rho_gap_delta_mean_kept = None
    last_rho_gap_delta_pos_frac_kept = None
    last_rho_gap_delta_mean_seq_all = None
    last_rho_gap_delta_median_seq_all = None
    last_rho_gap_delta_p90_seq_all = None
    last_rho_gap_delta_pos_frac_seq_all = None
    last_rho_gap_delta_pos_mean_seq_all = None
    last_rho_gap_delta_mean_seq_kept = None
    last_rho_gap_delta_pos_frac_seq_kept = None

    # Track mean train loss across all microsteps in each optimizer step.
    opt_step_loss_sum = 0.0
    opt_step_loss_count = 0
    opt_step_lm_loss_sum = 0.0
    opt_step_nextlat_loss_sum = 0.0
    opt_step_nextlat_persistence_sum = 0.0
    opt_step_nextlat_transitions = 0
    rho_accum = Rho1OptStepAccumulator()
    rho_gap_accum = None
    opt_step_wall_start = None

    for micro_step, (fixed_batch_index, batch) in enumerate(pbar, start=start_micro_step):
        if opt_step >= max_train_steps:
            break

        if profile_optimizer_steps and opt_step_loss_count == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            opt_step_wall_start = time.perf_counter()

        # Support both (x,y) and (x,y,meta)
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            input_ids, labels, meta = batch
        else:
            input_ids, labels = batch
            meta = None

        debug_batch_summary = summarize_batch(batch) if debug_cfg.enabled else None
        debug_opt_step_before = int(opt_step)
        debug_optimizer_step_occurred = False
        debug_lr_schedule_applied = False
        debug_lr_before = None
        debug_lr_after = None
        debug_grad_norm_preclip = None
        debug_grad_norm_postclip = None
        debug_param_norm = None
        debug_update_norm = None
        debug_grad_accum_count = 0
        debug_running_loss_mean = None
        rho_kept_tokens_batch = None
        loss_token_count_batch = None
        should_collect_rho_gap = bool(
            rho_enabled and ((int(opt_step) + 1) % int(RHO_GAP_DIAGNOSTICS_EVERY_STEPS) == 0)
        )
        if should_collect_rho_gap and rho_gap_accum is None:
            rho_gap_accum = Rho1GapOptStepAccumulator()
        if not should_collect_rho_gap:
            rho_gap_accum = None

        if debug_trace_handle is not None and int(opt_step) < int(debug_trace_steps):
            debug_trace_samples_written = _write_debug_batch_trace(
                handle=debug_trace_handle,
                input_ids=input_ids,
                labels=labels,
                meta=meta,
                loader_kind=loader_kind,
                rank=accelerator.process_index,
                world_size=accelerator.num_processes,
                global_step=int(opt_step) + 1,
                micro_step=int(micro_step),
                grad_accum_steps=int(grad_accum_steps),
                seq_len=int(seq_len),
                sample_index_start=int(debug_trace_samples_written),
                global_offset_map=debug_trace_global_offset_map,
            )

        attention_kwargs = attention_forward_kwargs(
            input_ids, attention_mode=attention_mode,
            bos_token_id=document_bos_token_id, device=device,
        )
        input_ids = input_ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # meta is CPU-side; keep it lightweight
        if meta is not None:
            micro_meta_buf.append(meta)

        # throughput update
        ntok = int(input_ids.numel())
        tokens_seen_local_recent += ntok
        tokens_seen_local_total += ntok

        now = time.perf_counter()
        if accelerator.is_local_main_process and (now - last_report_t) >= REPORT_EVERY_S:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = now - last_report_t
            delta = tokens_seen_local_recent - last_report_tokens_local
            tps_local = delta / max(dt, 1e-9)
            tps_global = tps_local * accelerator.num_processes
            pbar.set_postfix_str(f"tok/s≈{tps_global:,.0f}")
            last_report_t = now
            last_report_tokens_local = tokens_seen_local_recent

        accumulate_modules = (model, nextlat_predictor) if nextlat_predictor is not None else (model,)
        with accelerator.accumulate(*accumulate_modules):
            with autocast_ctx():
                with sdpa_kernel(sdpa_backends):
                    outputs = (
                        model(input_ids=input_ids, output_hidden_states=True, **attention_kwargs)
                        if nextlat_enabled else model(input_ids=input_ids, **attention_kwargs)
                    )
                    logits = outputs.logits

                # Token-wise NLL over (B*T) positions.
                token_loss = F.cross_entropy(
                    logits[..., :loss_vocab_size].reshape(-1, loss_vocab_size),
                    labels.reshape(-1),
                    reduction="none",
                ).reshape_as(labels)

                rho_batch = compute_rho1_batch_result(
                    token_loss=token_loss,
                    shard_meta=meta,
                    opt_step=opt_step,
                    config=rho_config,
                    ref_loss_loader=ref_loss_loader,
                    gap_accumulator=rho_gap_accum,
                )

                lm_loss_raw = rho_batch.loss
                loss_raw = lm_loss_raw
                if nextlat_predictor is not None:
                    auxiliary_loss, persistence_loss, transition_count = nextlat_loss(
                        nextlat_predictor,
                        hidden_states=outputs.hidden_states[-1],
                        input_ids=input_ids,
                        input_embeddings=nextlat_input_embeddings,
                        special_token_ids=nextlat_special_ids,
                    )
                    loss_raw = lm_loss_raw + nextlat_weight * auxiliary_loss
                    valid_transitions = int(transition_count)
                    opt_step_nextlat_loss_sum += float(auxiliary_loss.detach()) * valid_transitions
                    opt_step_nextlat_persistence_sum += float(persistence_loss) * valid_transitions
                    opt_step_nextlat_transitions += valid_transitions
                loss_raw_item = float(loss_raw.detach().item())
                opt_step_loss_sum += loss_raw_item
                opt_step_lm_loss_sum += float(lm_loss_raw.detach())
                opt_step_loss_count += 1
                rho_accum.update(rho_batch)
                rho_kept_tokens_batch = rho_batch.kept_tokens
                loss_token_count_batch = int(labels.numel())
                if rho_kept_tokens_batch is not None:
                    loss_token_count_batch = int(rho_kept_tokens_batch)
                debug_grad_accum_count = int(opt_step_loss_count)
                debug_running_loss_mean = opt_step_loss_sum / max(1, opt_step_loss_count)

                # Accelerate handles grad-accum loss scaling inside accelerator.backward().
                loss = loss_raw

            accelerator.backward(loss)

            if accelerator.sync_gradients:
                debug_optimizer_step_occurred = True
                debug_lr_schedule_applied = True
                for param_group in optimizer.param_groups:
                    base_lr = float(param_group.get("base_lr", learning_rate))
                    param_group["lr"] = get_llmc_lr(
                        step=opt_step,
                        learning_rate=base_lr,
                        warmup_iters=warmup_iters,
                        num_iterations=max_train_steps,
                        learning_rate_decay_frac=learning_rate_decay_frac,
                    )

                # norms + lr before update
                lr_before = get_current_lr(optimizer)
                debug_lr_before = lr_before

                if grad_clip > 0:
                    grad_norm_preclip = float(
                        accelerator.clip_grad_norm_(
                            list(model.parameters()) + (
                                list(nextlat_predictor.parameters()) if nextlat_predictor is not None else []
                            ), grad_clip,
                        )
                    )
                    grad_norm_postclip = global_grad_norm_l2(
                        torch.nn.ModuleList([model, nextlat_predictor])
                        if nextlat_predictor is not None else model
                    )
                else:
                    grad_norm_preclip = global_grad_norm_l2(
                        torch.nn.ModuleList([model, nextlat_predictor])
                        if nextlat_predictor is not None else model
                    )
                    grad_norm_postclip = None

                debug_grad_norm_preclip = grad_norm_preclip
                debug_grad_norm_postclip = grad_norm_postclip
                debug_param_snapshot = None
                if debug_cfg.compute_update_norm and accelerator.is_main_process:
                    debug_param_snapshot = maybe_snapshot_parameters(
                        accelerator.unwrap_model(model),
                        enabled=True,
                    )

                optimizer_step_seconds = None
                if profile_optimizer_steps:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    optimizer_step_start = time.perf_counter()
                optimizer.step()
                if profile_optimizer_steps:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    optimizer_step_seconds = time.perf_counter() - optimizer_step_start
                optimizer.zero_grad(set_to_none=True)
                step_wall_seconds = None
                if profile_optimizer_steps and opt_step_wall_start is not None:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    step_wall_seconds = time.perf_counter() - opt_step_wall_start
                    opt_step_wall_start = None
                opt_step += 1

                lr_after = get_current_lr(optimizer)
                debug_lr_after = lr_after

                # param norm after update (main only to reduce overhead)
                param_norm = None
                if accelerator.is_main_process:
                    unwrapped_model = accelerator.unwrap_model(model)
                    param_norm = global_param_norm_l2(unwrapped_model)
                    debug_update_norm = compute_update_norm_l2(unwrapped_model, debug_param_snapshot)

                # stash last-step scalars
                last_lr = lr_after
                last_grad_norm = grad_norm_preclip
                last_param_norm = param_norm
                debug_param_norm = param_norm
                last_train_loss = opt_step_loss_sum / max(1, opt_step_loss_count)
                last_lm_loss = opt_step_lm_loss_sum / max(1, opt_step_loss_count)
                last_nextlat_loss = (
                    opt_step_nextlat_loss_sum / max(1, opt_step_nextlat_transitions)
                    if nextlat_predictor is not None else None
                )
                last_nextlat_persistence = (
                    opt_step_nextlat_persistence_sum / max(1, opt_step_nextlat_transitions)
                    if nextlat_predictor is not None else None
                )
                last_nextlat_transitions = opt_step_nextlat_transitions if nextlat_predictor is not None else None
                last_train_loss_micro = loss_raw_item
                debug_running_loss_mean = last_train_loss
                rho_summary = rho_accum.finalize()
                last_rho_keep_frac = rho_summary.keep_frac_mean
                last_rho_kept_tokens = rho_summary.kept_tokens_mean
                last_rho_keep_seq_frac = rho_summary.keep_seq_frac_mean
                last_rho_kept_sequences = rho_summary.kept_sequences_mean
                last_rho_ref_loss_mean = rho_summary.ref_loss_mean
                rho_gap_summary = rho_gap_accum.finalize() if rho_gap_accum is not None else None
                last_rho_gap_delta_mean_all = (
                    rho_gap_summary.delta_mean_all if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_median_all = (
                    rho_gap_summary.delta_median_all if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_p90_all = (
                    rho_gap_summary.delta_p90_all if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_pos_frac_all = (
                    rho_gap_summary.delta_pos_frac_all if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_pos_mean_all = (
                    rho_gap_summary.delta_pos_mean_all if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_mean_kept = (
                    rho_gap_summary.delta_mean_kept if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_pos_frac_kept = (
                    rho_gap_summary.delta_pos_frac_kept if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_mean_seq_all = (
                    rho_gap_summary.delta_mean_seq_all if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_median_seq_all = (
                    rho_gap_summary.delta_median_seq_all if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_p90_seq_all = (
                    rho_gap_summary.delta_p90_seq_all if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_pos_frac_seq_all = (
                    rho_gap_summary.delta_pos_frac_seq_all if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_pos_mean_seq_all = (
                    rho_gap_summary.delta_pos_mean_seq_all if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_mean_seq_kept = (
                    rho_gap_summary.delta_mean_seq_kept if rho_gap_summary is not None else None
                )
                last_rho_gap_delta_pos_frac_seq_kept = (
                    rho_gap_summary.delta_pos_frac_seq_kept if rho_gap_summary is not None else None
                )
                opt_step_loss_sum = 0.0
                opt_step_loss_count = 0
                opt_step_lm_loss_sum = 0.0
                opt_step_nextlat_loss_sum = 0.0
                opt_step_nextlat_persistence_sum = 0.0
                opt_step_nextlat_transitions = 0
                rho_accum.reset()
                rho_gap_accum = None

                # Approx global tokens seen so far (assumes each rank runs same # microbatches)
                tokens_seen_global_approx = int(tokens_seen_local_total * accelerator.num_processes)

                # Step-level scalars record (main only)
                if accelerator.is_main_process:
                    cuda_memory_allocated_mb = None
                    cuda_memory_reserved_mb = None
                    cuda_max_memory_allocated_mb = None
                    cuda_max_memory_reserved_mb = None
                    if device.type == "cuda":
                        bytes_per_mb = 1024.0 * 1024.0
                        cuda_memory_allocated_mb = float(
                            torch.cuda.memory_allocated(device) / bytes_per_mb
                        )
                        cuda_memory_reserved_mb = float(
                            torch.cuda.memory_reserved(device) / bytes_per_mb
                        )
                        cuda_max_memory_allocated_mb = float(
                            torch.cuda.max_memory_allocated(device) / bytes_per_mb
                        )
                        cuda_max_memory_reserved_mb = float(
                            torch.cuda.max_memory_reserved(device) / bytes_per_mb
                        )
                    append_jsonl(scalars_path, {
                        "type": "scalars",
                        "step": opt_step,
                        "timestamp": datetime.now().isoformat(),
                        "lr_before_step": lr_before,
                        "lr_after_step": lr_after,
                        "train_loss_raw_last": last_train_loss_micro,
                        "train_loss_opt_step_mean": last_train_loss,
                        "train_lm_loss_opt_step_mean": last_lm_loss,
                        "nextlat_loss_opt_step_mean": last_nextlat_loss,
                        "nextlat_persistence_loss_opt_step_mean": last_nextlat_persistence,
                        "nextlat_valid_transitions": last_nextlat_transitions,
                        "grad_norm_l2_preclip": grad_norm_preclip,
                        "grad_norm_l2_postclip": grad_norm_postclip,
                        "param_norm_l2": param_norm,
                        "tokens_seen_global_approx": tokens_seen_global_approx,
                        "tokens_per_opt_step_global": int(effective_total_tokens),
                        "optimizer": str(optimizer_name),
                        "attention_mode": attention_mode,
                        "optimizer_use_fused": bool(use_fused),
                        "muon_batch_updates": (
                            bool(muon_batch_updates) if optimizer_name == "muon_pe" else None
                        ),
                        "optimizer_step_ms": (
                            float(optimizer_step_seconds * 1000.0)
                            if optimizer_step_seconds is not None else None
                        ),
                        "step_wall_ms": (
                            float(step_wall_seconds * 1000.0)
                            if step_wall_seconds is not None else None
                        ),
                        "cuda_memory_allocated_mb": cuda_memory_allocated_mb,
                        "cuda_memory_reserved_mb": cuda_memory_reserved_mb,
                        "cuda_max_memory_allocated_mb": cuda_max_memory_allocated_mb,
                        "cuda_max_memory_reserved_mb": cuda_max_memory_reserved_mb,
                        "world_size": accelerator.num_processes,
                        "grad_accum_steps": int(grad_accum_steps),
                        "micro_batch_size": int(micro_batch_size),
                        "seq_len": int(seq_len),
                        "llama_model_pad_token_id": (
                            None if model_arch in {"llama", "qwen3"} else int(model_pad_token_id)
                        ),
                        "rho_enabled": bool(rho_enabled),
                        "rho_mode": (rho_mode if rho_enabled else None),
                        "rho_granularity": (rho_granularity if rho_enabled else None),
                        "rho_keep_frac_target": (float(rho_keep_frac) if rho_enabled else None),
                        "rho_keep_frac_mean": (float(last_rho_keep_frac) if last_rho_keep_frac is not None else None),
                        "rho_kept_tokens_mean": (int(last_rho_kept_tokens) if last_rho_kept_tokens is not None else None),
                        "rho_keep_seq_frac_mean": (
                            float(last_rho_keep_seq_frac) if last_rho_keep_seq_frac is not None else None
                        ),
                        "rho_kept_sequences_mean": (
                            int(last_rho_kept_sequences) if last_rho_kept_sequences is not None else None
                        ),
                        "rho_ref_loss_mean": (float(last_rho_ref_loss_mean) if last_rho_ref_loss_mean is not None else None),
                        "rho_warmup_steps": (int(rho_warmup_steps) if rho_enabled else None),
                        "rho_ref_loss_cap": (float(rho_ref_loss_cap) if rho_enabled else None),
                        "rho_gap_metrics_every_steps": (
                            int(RHO_GAP_DIAGNOSTICS_EVERY_STEPS) if rho_enabled else None
                        ),
                        "delta_mean_all": (
                            float(last_rho_gap_delta_mean_all)
                            if last_rho_gap_delta_mean_all is not None else None
                        ),
                        "delta_median_all": (
                            float(last_rho_gap_delta_median_all)
                            if last_rho_gap_delta_median_all is not None else None
                        ),
                        "delta_p90_all": (
                            float(last_rho_gap_delta_p90_all)
                            if last_rho_gap_delta_p90_all is not None else None
                        ),
                        "delta_pos_frac_all": (
                            float(last_rho_gap_delta_pos_frac_all)
                            if last_rho_gap_delta_pos_frac_all is not None else None
                        ),
                        "delta_pos_mean_all": (
                            float(last_rho_gap_delta_pos_mean_all)
                            if last_rho_gap_delta_pos_mean_all is not None else None
                        ),
                        "delta_mean_kept": (
                            float(last_rho_gap_delta_mean_kept)
                            if last_rho_gap_delta_mean_kept is not None else None
                        ),
                        "delta_pos_frac_kept": (
                            float(last_rho_gap_delta_pos_frac_kept)
                            if last_rho_gap_delta_pos_frac_kept is not None else None
                        ),
                        "delta_mean_seq_all": (
                            float(last_rho_gap_delta_mean_seq_all)
                            if last_rho_gap_delta_mean_seq_all is not None else None
                        ),
                        "delta_median_seq_all": (
                            float(last_rho_gap_delta_median_seq_all)
                            if last_rho_gap_delta_median_seq_all is not None else None
                        ),
                        "delta_p90_seq_all": (
                            float(last_rho_gap_delta_p90_seq_all)
                            if last_rho_gap_delta_p90_seq_all is not None else None
                        ),
                        "delta_pos_frac_seq_all": (
                            float(last_rho_gap_delta_pos_frac_seq_all)
                            if last_rho_gap_delta_pos_frac_seq_all is not None else None
                        ),
                        "delta_pos_mean_seq_all": (
                            float(last_rho_gap_delta_pos_mean_seq_all)
                            if last_rho_gap_delta_pos_mean_seq_all is not None else None
                        ),
                        "delta_mean_seq_kept": (
                            float(last_rho_gap_delta_mean_seq_kept)
                            if last_rho_gap_delta_mean_seq_kept is not None else None
                        ),
                        "delta_pos_frac_seq_kept": (
                            float(last_rho_gap_delta_pos_frac_seq_kept)
                            if last_rho_gap_delta_pos_frac_seq_kept is not None else None
                        ),
                    })

        if debug_cfg.enabled and debug_batch_summary is not None:
            tokens_seen_global_approx = int(tokens_seen_local_total * accelerator.num_processes)
            write_step_debug_record(
                debug_jsonl_path,
                StepDebugRecord(
                    event="train_microstep",
                    timestamp=datetime.now().isoformat(),
                    script_name="research.bos_aligned_proto.training.trainer",
                    mode=debug_cfg.mode,
                    rank=int(accelerator.process_index),
                    world_size=int(accelerator.num_processes),
                    loader_kind=str(loader_kind),
                    optimizer_step_before=debug_opt_step_before,
                    optimizer_step_after=int(opt_step),
                    optimizer_step_target=(
                        int(opt_step) if debug_optimizer_step_occurred else int(debug_opt_step_before) + 1
                    ),
                    optimizer_step_occurred=bool(debug_optimizer_step_occurred),
                    scheduler_step_occurred=False,
                    lr_schedule_applied=bool(debug_lr_schedule_applied),
                    global_micro_step=int(micro_step) + 1,
                    micro_step_in_optimizer_step=int(debug_grad_accum_count),
                    grad_accum_steps=int(grad_accum_steps),
                    grad_accum_count=int(debug_grad_accum_count),
                    train_loss_raw=float(loss_raw_item),
                    train_loss_opt_step_running_mean=float(debug_running_loss_mean),
                    lr_before_step=debug_lr_before,
                    lr_after_step=debug_lr_after,
                    lr_current=float(get_current_lr(optimizer)),
                    grad_norm_l2_preclip=debug_grad_norm_preclip,
                    grad_norm_l2_postclip=debug_grad_norm_postclip,
                    param_norm_l2=debug_param_norm,
                    update_norm_l2=debug_update_norm,
                    optimizer_use_fused=bool(use_fused),
                    tokens_this_microstep=int(ntok),
                    tokens_seen_local_total=int(tokens_seen_local_total),
                    tokens_seen_global_approx=int(tokens_seen_global_approx),
                    tokens_per_opt_step_global=int(effective_total_tokens),
                    fixed_batch_mode=bool(debug_cfg.overfit_batches > 0),
                    fixed_batch_index=(None if fixed_batch_index is None else int(fixed_batch_index)),
                    cached_batch_count=int(len(debug_cached_batches)),
                    input_shape=list(debug_batch_summary["input_shape"]),
                    label_shape=list(debug_batch_summary["label_shape"]),
                    label_ignore_count=int(debug_batch_summary["label_ignore_count"]),
                    input_ids_sha1=str(debug_batch_summary["input_ids_sha1"]),
                    labels_sha1=str(debug_batch_summary["labels_sha1"]),
                    meta_present=bool(debug_batch_summary["meta_present"]),
                    meta_sha1=debug_batch_summary["meta_sha1"],
                ),
            )

        # Loss-weighted stats use the same token count as the training loss.
        bs_tokens = int(labels.numel())
        if loss_token_count_batch is not None:
            bs_tokens = int(loss_token_count_batch)
        loss_val = loss_raw_item
        total_loss_sum += loss_val * bs_tokens
        total_tokens += bs_tokens
        win_loss_sum += loss_val * bs_tokens
        win_tokens += bs_tokens

        # Exposure snapshot (per rank file) at optimizer-step boundary
        if accelerator.sync_gradients:
            if exposure_every > 0 and (opt_step % exposure_every == 0):
                flat = []
                for m in micro_meta_buf:
                    flat.extend(_flatten_meta(m))

                rec = {
                    "type": "exposure",
                    "step": opt_step,
                    "timestamp": datetime.now().isoformat(),
                    "rank": accelerator.process_index,
                    "world_size": accelerator.num_processes,
                    "tokens_seen_local_total": int(tokens_seen_local_total),
                    "tokens_seen_global_approx": int(tokens_seen_local_total * accelerator.num_processes),
                    "tokens_per_opt_step_global": int(effective_total_tokens),
                    "micro_batches": [
                        {
                            "shard_idx": d.get("shard_idx"),
                            "shard_path": d.get("shard_path"),
                            "block_idx": d.get("block_idx"),
                            "start": d.get("start"),
                            "end": d.get("end"),
                            "worker_id": d.get("worker_id"),
                            "num_workers": d.get("num_workers"),
                        }
                        for d in flat if isinstance(d, dict)
                    ],
                }
                try:
                    append_jsonl(exposure_path, rec)
                except OSError as e:
                    if accelerator.is_local_main_process:
                        print(f"[warn] could not write exposure log to {exposure_path}: {e}")

            # clear buffer every optimizer step
            micro_meta_buf = []

        # -------------------------------------------------------------
        # Rank0-ish logging (Lightweight, no barriers)
        # -------------------------------------------------------------
        if accelerator.sync_gradients and accelerator.is_local_main_process:
            step_train_loss = float(last_train_loss) if last_train_loss is not None else loss_val
            train_loss_history.append((opt_step - 1, step_train_loss))

            if opt_step % LOG_EVERY == 0:
                avg = win_loss_sum / max(1, win_tokens)
                print(f"[Opt {opt_step:07d}/{max_train_steps}] last={step_train_loss:.4f} avg_token={avg:.4f}")
                win_loss_sum = 0.0
                win_tokens = 0

            # Generation check (Rank 0 only)
            if can_probe_generate and opt_step % 199 == 0:
                prompts = [
                    "Sunlight filtered through the ancient oak’s twisting branches.",
                    "A curious cat perched on the windowsill.",
                    "In the dim control room, tiny lights blinked like a field of artificial stars.",
                    "John believes his keys are in his pocket, but they are actually on the table. He reaches into his pocket to find ",
                    "Alice loves spicy food, while Bob hates it. When the waiter brought the extra-hot curry, Alice smiled, but Bob ",
                    "The explorer doubted the old rope bridge was safe. Before stepping onto it, she carefully ",
                    "The dog desperately wanted the steak on the high counter, but it was too short to reach. To get the food, it started to ",
                    "Mark didn't mean to bump into the stranger. Feeling bad about the accident, he quickly turned around to say ",
                ]
                model.eval()
                with torch.no_grad():
                    txt = random.choice(prompts)
                    inp = tokenizer.encode(txt, return_tensors="pt").to(device)
                    out = accelerator.unwrap_model(model).generate(inp, max_length=100, do_sample=True)
                    gen_txt = tokenizer.decode(out[0], skip_special_tokens=True)
                    print(f"Generated: {gen_txt}")
                model.train()

        # -------------------------------------------------------------
        # [FIXED] PARALLEL VALIDATION (Runs on ALL ranks)
        # -------------------------------------------------------------
        if accelerator.sync_gradients:
            do_eval = (eval_every > 0 and opt_step % eval_every == 0)

            if do_eval:
                current_val_loss = run_parallel_validation(
                    accelerator=accelerator,
                    model=model,
                    val_loader=val_loader,
                    device=device,
                    autocast_ctx=autocast_ctx,
                    sdpa_backends=sdpa_backends,
                    loss_vocab_size=loss_vocab_size,
                    step=opt_step,
                    val_batch_limit=VAL_BATCH_LIMIT,
                    append_jsonl_fn=append_jsonl,
                    scalars_path=scalars_path,
                    attention_mode=attention_mode,
                    document_bos_token_id=document_bos_token_id,
                )
                if accelerator.is_main_process:
                    val_loss_history.append((opt_step, current_val_loss))

        # -------------------------------------------------------------
        # EWoK eval + checkpointing
        # -------------------------------------------------------------
        if accelerator.sync_gradients and (opt_step > 0):
            do_save = (save_every > 0 and opt_step % save_every == 0)
            do_rho_warmup_save = _should_save_rho_warmup_checkpoint(
                rho_enabled=rho_enabled,
                rho_warmup_steps=rho_warmup_steps,
                opt_step=opt_step,
            )
            do_hellaswag = (hellaswag_every > 0 and opt_step % hellaswag_every == 0)
            do_core = (core_every > 0 and opt_step % core_every == 0)
            do_ewok = (ewok_every > 0 and opt_step % ewok_every == 0)

            if do_hellaswag:
                hellaswag_disabled, hellaswag_ds, hellaswag_max_seq_len = run_hellaswag_eval_step(
                    accelerator=accelerator,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    hellaswag_eval_module=hellaswag_eval,
                    hellaswag_disabled=hellaswag_disabled,
                    hellaswag_ds=hellaswag_ds,
                    hellaswag_max_seq_len=hellaswag_max_seq_len,
                    hellaswag_dataset=hellaswag_dataset,
                    hellaswag_dataset_config=hellaswag_dataset_config,
                    hellaswag_split=hellaswag_split,
                    hellaswag_local_files_only=hellaswag_local_files_only,
                    hellaswag_max_examples=hellaswag_max_examples,
                    hellaswag_batch_size=hellaswag_batch_size,
                    opt_step=opt_step,
                    last_train_loss=last_train_loss,
                    loss_val=loss_val,
                    last_lr=last_lr,
                    optimizer=optimizer,
                    tokens_seen_local_total=tokens_seen_local_total,
                    scalars_path=scalars_path,
                    hellaswag_metrics_path=hellaswag_metrics_path,
                    step_metrics=step_metrics,
                    metrics_path=metrics_path,
                    append_jsonl_fn=append_jsonl,
                    save_metrics_fn=save_metrics,
                    get_current_lr_fn=get_current_lr,
                    release_eval_memory_fn=release_eval_memory,
                )

            if do_core:
                core_disabled = run_core_eval_step(
                    accelerator=accelerator,
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    core_eval_module=core_eval,
                    core_disabled=core_disabled,
                    core_bundle_dir=core_bundle_dir,
                    core_local_files_only=core_local_files_only,
                    core_max_per_task=core_max_per_task,
                    opt_step=opt_step,
                    last_train_loss=last_train_loss,
                    loss_val=loss_val,
                    last_lr=last_lr,
                    optimizer=optimizer,
                    tokens_seen_local_total=tokens_seen_local_total,
                    scalars_path=scalars_path,
                    core_metrics_path=core_metrics_path,
                    step_metrics=step_metrics,
                    metrics_path=metrics_path,
                    append_jsonl_fn=append_jsonl,
                    save_metrics_fn=save_metrics,
                    get_current_lr_fn=get_current_lr,
                    release_eval_memory_fn=release_eval_memory,
                )

            if do_ewok:
                run_ewok_eval_step(
                    accelerator=accelerator,
                    model=model,
                    tokenizer=tokenizer,
                    evaluate_fn=evaluate,
                    ewok_batch_size=ewok_batch_size,
                    ewok_reductions=ewok_reductions,
                    opt_step=opt_step,
                    last_train_loss=last_train_loss,
                    loss_val=loss_val,
                    last_lr=last_lr,
                    last_grad_norm=last_grad_norm,
                    last_param_norm=last_param_norm,
                    optimizer=optimizer,
                    tokens_seen_local_total=tokens_seen_local_total,
                    ewok_items_path=ewok_items_path,
                    step_metrics=step_metrics,
                    metrics_path=metrics_path,
                    ewok_row_category_lookup=ewok_row_category_lookup,
                    ewok_category_columns=ewok_category_columns,
                    append_jsonl_fn=append_jsonl,
                    save_metrics_fn=save_metrics,
                    get_current_lr_fn=get_current_lr,
                    to_jsonable_fn=to_jsonable,
                    release_eval_memory_fn=release_eval_memory,
                )
                if accelerator.is_main_process:
                    refresh_ewok_analysis_plots(
                        step_metrics,
                        analysis_plot_dir,
                        include_sum_plots=include_ewok_sum_plots,
                    )

            if do_save:
                save_plot()
                save_checkpoint("periodic", opt_step)
            if do_rho_warmup_save:
                save_plot()
                save_checkpoint("rho_warmup", opt_step)

    if debug_trace_handle is not None:
        debug_trace_handle.flush()
        debug_trace_handle.close()

    # Finalize
    accelerator.wait_for_everyone()

    if debug_trace_data and accelerator.is_main_process and os.path.exists(ANALYZE_RANK_OVERLAP_SCRIPT):
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    ANALYZE_RANK_OVERLAP_SCRIPT,
                    "--trace-dir",
                    debug_trace_dir,
                    "--output-dir",
                    debug_trace_dir,
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0:
                print(f"Generated overlap summary at {debug_trace_summary_path}")
                if proc.stdout:
                    print(proc.stdout.strip())
            else:
                print(f"[warn] analyze_rank_overlap.py exited with code {proc.returncode}; skipping summary.")
                if proc.stderr:
                    print(proc.stderr.strip())
        except Exception as exc:
            print(f"[warn] failed to run analyze_rank_overlap.py: {exc}")

    if accelerator.is_local_main_process:
        avg_loss = total_loss_sum / max(1, total_tokens)
        print(f"⇨ Done. token-avg loss = {avg_loss:.4f}")
        save_plot()

    # Record an exact final validation point when the last optimizer step is
    # not already on the periodic validation cadence.
    if eval_every > 0 and opt_step > 0 and opt_step % eval_every != 0:
        current_val_loss = run_parallel_validation(
            accelerator=accelerator,
            model=model,
            val_loader=val_loader,
            device=device,
            autocast_ctx=autocast_ctx,
            sdpa_backends=sdpa_backends,
            loss_vocab_size=loss_vocab_size,
            step=opt_step,
            val_batch_limit=VAL_BATCH_LIMIT,
            append_jsonl_fn=append_jsonl,
            scalars_path=scalars_path,
            attention_mode=attention_mode,
            document_bos_token_id=document_bos_token_id,
        )
        if accelerator.is_main_process:
            val_loss_history.append((opt_step, current_val_loss))
            save_plot()

    # Final CORE / EWoK (+ per-item) + final checkpoint
    accelerator.wait_for_everyone()
    if core_every > 0:
        core_disabled = run_core_eval_step(
            accelerator=accelerator,
            model=model,
            tokenizer=tokenizer,
            device=device,
            core_eval_module=core_eval,
            core_disabled=core_disabled,
            core_bundle_dir=core_bundle_dir,
            core_local_files_only=core_local_files_only,
            core_max_per_task=core_max_per_task,
            opt_step=opt_step,
            last_train_loss=last_train_loss,
            loss_val=float(last_train_loss) if last_train_loss is not None else 0.0,
            last_lr=last_lr,
            optimizer=optimizer,
            tokens_seen_local_total=tokens_seen_local_total,
            scalars_path=scalars_path,
            core_metrics_path=core_metrics_path,
            step_metrics=step_metrics,
            metrics_path=metrics_path,
            append_jsonl_fn=append_jsonl,
            save_metrics_fn=save_metrics,
            get_current_lr_fn=get_current_lr,
            release_eval_memory_fn=release_eval_memory,
            final=True,
        )

    if accelerator.is_main_process and not skip_final_ewok:
        run_final_ewok_eval_main_process(
            accelerator=accelerator,
            model=model,
            tokenizer=tokenizer,
            evaluate_fn=evaluate,
            ewok_batch_size=ewok_batch_size,
            ewok_reductions=ewok_reductions,
            opt_step=opt_step,
            optimizer=optimizer,
            tokens_seen_local_total=tokens_seen_local_total,
            ewok_items_path=ewok_items_path,
            step_metrics=step_metrics,
            metrics_path=metrics_path,
            ewok_row_category_lookup=ewok_row_category_lookup,
            ewok_category_columns=ewok_category_columns,
            append_jsonl_fn=append_jsonl,
            save_metrics_fn=save_metrics,
            get_current_lr_fn=get_current_lr,
            to_jsonable_fn=to_jsonable,
        )
        refresh_ewok_analysis_plots(
            step_metrics,
            analysis_plot_dir,
            include_sum_plots=include_ewok_sum_plots,
        )
    elif accelerator.is_main_process and skip_final_ewok:
        print("[info] skipping final EWoK evaluation (--skip_final_ewok)")

    if accelerator.is_main_process:
        refresh_ewok_analysis_plots(
            step_metrics,
            analysis_plot_dir,
            include_sum_plots=include_ewok_sum_plots,
        )

        # Auto-generate run-local analysis plots from step_metrics.json
        plot_script = PLOT_STEP_METRICS_SCRIPT
        plot_dir = analysis_plot_dir
        if os.path.exists(plot_script) and os.path.exists(metrics_path):
            try:
                cmd = [sys.executable, plot_script, "--metrics", metrics_path, "--output-dir", plot_dir]
                if include_ewok_sum_plots:
                    cmd.append("--include-ewok-sum-plots")
                proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
                if proc.returncode == 0:
                    print(f"Generated analysis plots in {plot_dir}")
                    if proc.stdout:
                        print(proc.stdout.strip())
                else:
                    print(f"[warn] plot_step_metrics.py exited with code {proc.returncode}; skipping auto-plots.")
                    if proc.stderr:
                        print(proc.stderr.strip())
            except Exception as exc:
                print(f"[warn] failed to run plot_step_metrics.py: {exc}")
        else:
            if not os.path.exists(plot_script):
                print(f"[warn] plot script not found at {plot_script}; skipping auto-plots.")
            else:
                print(f"[warn] metrics file not found at {metrics_path}; skipping auto-plots.")

    if save_final_checkpoint:
        save_checkpoint("final", opt_step)
    elif accelerator.is_main_process:
        print("[info] skipping final checkpoint save (--no-save_final_checkpoint)")

    if push_to_hub and accelerator.is_main_process:
        tokenizer.push_to_hub(out_dir)
        accelerator.unwrap_model(model).push_to_hub(out_dir)
        print(f"Pushed model to hub repo: {out_dir}")

    accelerator.wait_for_everyone()
    if debug_cfg.enabled and accelerator.is_main_process:
        debug_summary, debug_diff = finalize_debug_outputs(
            paths=debug_paths,
            compare_to=debug_cfg.compare_to,
        )
        print(f"Debug summary written to {debug_paths.summary_txt_path}")
        if debug_diff is not None:
            print(
                "Debug diff report written to "
                f"{debug_paths.diff_txt_path} (status={debug_diff.get('status')})"
            )
        elif debug_summary:
            print("Debug parity log finalized without external comparison.")

    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main(parse_args())
