import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from research.bos_aligned_proto.training import trainer as trainer_mod
from research.bos_aligned_proto.training.config import TrainConfig


VOCAB_SIZE = 64
EOS_TOKEN_ID = VOCAB_SIZE - 1


class _FakeTokenizer:
    def __init__(self, name_or_path: str = "fake-qwen3-tok") -> None:
        self.name_or_path = name_or_path
        self.vocab_size = VOCAB_SIZE
        self.bos_token = "<|eos|>"
        self.eos_token = "<|eos|>"
        self.pad_token = "<|eos|>"
        self.unk_token = None
        self.bos_token_id = EOS_TOKEN_ID
        self.eos_token_id = EOS_TOKEN_ID
        self.pad_token_id = EOS_TOKEN_ID
        self.unk_token_id = None
        self._vocab = {f"tok_{i}": i for i in range(VOCAB_SIZE - 1)}
        self._vocab[self.eos_token] = EOS_TOKEN_ID

    def __len__(self) -> int:
        return VOCAB_SIZE

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def save_pretrained(self, path: str) -> None:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        (target / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "FakeTokenizer",
                    "bos_token": self.bos_token,
                    "eos_token": self.eos_token,
                    "pad_token": self.pad_token,
                    "eos_token_id": self.eos_token_id,
                    "pad_token_id": self.pad_token_id,
                    "vocab_size": self.vocab_size,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def _write_u16(path: Path, values: list[int]) -> None:
    np.asarray(values, dtype=np.uint16).tofile(path)


def _make_tiny_stream_shards(tmp_path: Path) -> Path:
    data_dir = tmp_path / "tiny_qwen3_stream"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "meta.json").write_text(
        json.dumps({"tokenizer": "fake-qwen3-tok", "dtype": "uint16"}),
        encoding="utf-8",
    )
    # Include EOS_TOKEN_ID explicitly inside both shards to exercise the
    # Qwen3 model_pad_token_id=None safeguard against padding_idx NaNs.
    train_tokens = [
        EOS_TOKEN_ID if idx % 7 == 0 else (idx % (VOCAB_SIZE - 1))
        for idx in range(512)
    ]
    val_tokens = [
        EOS_TOKEN_ID if idx % 9 == 0 else ((idx * 3) % (VOCAB_SIZE - 1))
        for idx in range(128)
    ]
    _write_u16(data_dir / "train_000000.bin", train_tokens)
    _write_u16(data_dir / "val_000000.bin", val_tokens)
    return data_dir


def _patch_cpu_offline_env(monkeypatch: pytest.MonkeyPatch) -> None:
    real_accelerator_cls = trainer_mod.Accelerator

    def _cpu_accelerator(*args, **kwargs):
        kwargs.setdefault("cpu", True)
        return real_accelerator_cls(*args, **kwargs)

    monkeypatch.setattr(trainer_mod, "Accelerator", _cpu_accelerator)
    monkeypatch.setattr(
        trainer_mod.AutoTokenizer,
        "from_pretrained",
        lambda name_or_path, *args, **kwargs: _FakeTokenizer(str(name_or_path)),
    )
    monkeypatch.setattr(
        trainer_mod.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )


def _tiny_qwen3_cfg(
    data_dir: Path,
    experiments_dir: Path,
    **overrides,
) -> TrainConfig:
    base = dict(
        loader_kind="stream",
        seed=123,
        mixed_precision="no",
        micro_batch_size=2,
        total_batch_tokens=32,
        max_train_steps=2,
        data_dir=str(data_dir),
        experiments_dir=str(experiments_dir),
        seq_len=16,
        vocab_size=VOCAB_SIZE,
        model_arch="qwen3",
        n_embd=32,
        n_head=4,
        n_layer=2,
        qwen_intermediate_size=64,
        qwen_num_key_value_heads=2,
        qwen_head_dim=8,
        qwen_tie_word_embeddings=True,
        rope_theta=10000.0,
        use_liger_kernel=False,
        num_workers=0,
        shuffle_blocks=False,
        grad_clip=1.0,
        learning_rate=1e-3,
        warmup_iters=1,
        learning_rate_decay_frac=0.1,
        optimizer="adamw",
        weight_decay=0.01,
        eval_every=0,
        hellaswag_every=0,
        core_every=0,
        ewok_every=0,
        save_every=0,
        save_final_checkpoint=True,
        exposure_every=0,
        skip_final_ewok=True,
        push_to_hub=False,
    )
    base.update(overrides)
    return TrainConfig(**base)


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_optimizer_disables_fused_until_params_are_on_accelerator_device() -> None:
    model = torch.nn.Sequential(
        torch.nn.Embedding(VOCAB_SIZE, 16),
        torch.nn.Linear(16, VOCAB_SIZE),
    )
    optimizer, _, _, use_fused = trainer_mod.build_llmc_style_optimizer(
        model=model,
        learning_rate=1e-3,
        weight_decay=0.0,
        beta1=0.9,
        beta2=0.95,
        device=torch.device("cuda"),
    )
    assert use_fused is False
    if "fused" in inspect.signature(torch.optim.AdamW).parameters:
        assert optimizer.defaults.get("fused", False) is False


def test_qwen3_train_checkpoint_and_resume_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_cpu_offline_env(monkeypatch)
    data_dir = _make_tiny_stream_shards(tmp_path)
    experiments_dir = tmp_path / "runs"

    trainer_mod.main(
        _tiny_qwen3_cfg(
            data_dir,
            experiments_dir,
            max_train_steps=2,
            eval_every=2,
            save_every=1,
            exposure_every=1,
        )
    )

    run_dirs = sorted(experiments_dir.glob("babygpt_fineweb_stream_*qwen3_*"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    step1_ckpt = run_dir / "ckpt_periodic_step0000001"
    step2_ckpt = run_dir / "ckpt_final_step0000002"
    for ckpt in (step1_ckpt, step2_ckpt):
        assert ckpt.is_dir()
        assert (ckpt / "config.json").exists()
        assert (ckpt / "model.safetensors").exists() or (ckpt / "pytorch_model.bin").exists()
        assert (ckpt / "optimizer.pt").exists()
        assert (ckpt / "trainer_state.json").exists()
        assert (ckpt / "tokenizer_config.json").exists()

    saved_cfg = json.loads((step2_ckpt / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["model_type"] == "qwen3"
    assert saved_cfg.get("pad_token_id") is None
    assert saved_cfg["num_key_value_heads"] == 2
    assert saved_cfg["head_dim"] == 8
    assert saved_cfg["intermediate_size"] == 64

    reloaded = trainer_mod.AutoModelForCausalLM.from_pretrained(str(step2_ckpt))
    assert reloaded.config.pad_token_id is None
    assert reloaded.get_input_embeddings().padding_idx is None

    step2_state = json.loads((step2_ckpt / "trainer_state.json").read_text(encoding="utf-8"))
    assert step2_state["opt_step"] == 2
    assert step2_state["llama_model_pad_token_id"] is None
    assert step2_state["tokens_seen_local_total"] == 64

    scalars = _read_jsonl(run_dir / "scalars.jsonl")
    assert any(row.get("type") == "val_loss" and math.isfinite(row["val_loss"]) for row in scalars)
    assert (run_dir / "exposures" / "exposures_rank0000.jsonl").exists()

    # Resume from the step-1 periodic checkpoint and advance to step 3.
    trainer_mod.main(
        _tiny_qwen3_cfg(
            data_dir,
            experiments_dir,
            max_train_steps=3,
            eval_every=0,
            save_every=0,
            exposure_every=1,
            resume_from_run=str(step1_ckpt),
        )
    )

    step3_ckpt = run_dir / "ckpt_final_step0000003"
    assert step3_ckpt.is_dir()
    step3_state = json.loads((step3_ckpt / "trainer_state.json").read_text(encoding="utf-8"))
    assert step3_state["opt_step"] == 3
    assert step3_state["micro_steps_seen"] == 3
    assert step3_state["tokens_seen_local_total"] == 96

    resume_history = _read_jsonl(run_dir / "resume_history.jsonl")
    assert len(resume_history) == 1
    assert resume_history[0]["resume_step_hint"] == 1


def test_qwen3_muon_pe_and_init_from_ckpt_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_cpu_offline_env(monkeypatch)
    data_dir = _make_tiny_stream_shards(tmp_path)
    experiments_dir = tmp_path / "runs_muon"

    trainer_mod.main(
        _tiny_qwen3_cfg(
            data_dir,
            experiments_dir,
            optimizer="muon_pe",
            muon_lr=0.02,
            muon_ns_steps=3,
            muon_batch_updates=True,
            max_train_steps=2,
            eval_every=2,
        )
    )

    run_dirs = sorted(experiments_dir.glob("babygpt_fineweb_stream_*qwen3_*"))
    assert len(run_dirs) == 1
    base_ckpt = run_dirs[0] / "ckpt_final_step0000002"
    assert base_ckpt.is_dir()
    assert (base_ckpt / "optimizer.pt").exists()

    scalars = _read_jsonl(run_dirs[0] / "scalars.jsonl")
    val_rows = [row for row in scalars if row.get("type") == "val_loss"]
    assert val_rows and math.isfinite(val_rows[-1]["val_loss"])

    # Weight-only continuation via --init_from_ckpt into a new output directory.
    continued_dir = tmp_path / "runs_continued"
    trainer_mod.main(
        _tiny_qwen3_cfg(
            data_dir,
            continued_dir,
            optimizer="muon_pe",
            muon_ns_steps=3,
            max_train_steps=1,
            eval_every=1,
            init_from_ckpt=str(base_ckpt),
        )
    )
    cont_runs = sorted(continued_dir.glob("babygpt_fineweb_stream_*qwen3_*"))
    assert len(cont_runs) == 1
    cont_ckpt = cont_runs[0] / "ckpt_final_step0000001"
    assert cont_ckpt.is_dir()
    cont_state = json.loads((cont_ckpt / "trainer_state.json").read_text(encoding="utf-8"))
    assert cont_state["opt_step"] == 1

    # Mismatched Qwen3 GQA config should fail fast before training starts.
    with pytest.raises(ValueError, match="Checkpoint architecture does not match"):
        trainer_mod.main(
            _tiny_qwen3_cfg(
                data_dir,
                tmp_path / "runs_bad_arch",
                max_train_steps=1,
                qwen_num_key_value_heads=4,
                init_from_ckpt=str(base_ckpt),
            )
        )
