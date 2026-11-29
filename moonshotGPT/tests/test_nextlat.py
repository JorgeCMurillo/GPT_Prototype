"""Checks that the optional latent objective is masked and optimizer-safe."""

import torch

from research.bos_aligned_proto.training.config import parse_args
from research.bos_aligned_proto.training.nextlat import NextLatPredictor, nextlat_loss
from research.bos_aligned_proto.training.trainer import (
    build_llmc_style_optimizer,
    build_muon_pe_optimizer,
)


def test_nextlat_masks_document_boundaries_and_detaches_future() -> None:
    embedding = torch.nn.Embedding(8, 4)
    predictor = NextLatPredictor(4, 6)
    hidden = torch.randn(1, 5, 4, requires_grad=True)
    tokens = torch.tensor([[0, 1, 2, 3, 0]])
    loss, persistence, count = nextlat_loss(
        predictor, hidden_states=hidden, input_ids=tokens,
        input_embeddings=embedding, special_token_ids=(0,),
    )
    assert count.item() == 2  # Only 1→2 and 2→3, not transitions touching BOS/EOS.
    torch.testing.assert_close(loss, persistence)
    loss.backward()
    assert embedding.weight.grad is None
    assert hidden.grad[0, 4].abs().sum() == 0
    assert hidden.grad[0, 1].abs().sum() > 0

    empty_loss, _, empty_count = nextlat_loss(
        predictor, hidden_states=hidden.detach(),
        input_ids=torch.zeros_like(tokens), input_embeddings=embedding,
        special_token_ids=(0,),
    )
    assert empty_count.item() == 0
    assert empty_loss.item() == 0.0


def test_nextlat_extra_parameters_use_separate_adamw_rate() -> None:
    model = torch.nn.Sequential(torch.nn.Embedding(16, 8), torch.nn.Linear(8, 8))
    predictor = NextLatPredictor(8, 12)
    for optimizer in (
        build_llmc_style_optimizer(
            model, learning_rate=1e-4, weight_decay=0.1,
            beta1=0.9, beta2=0.95, device=torch.device("cpu"),
            nextlat_predictor=predictor, nextlat_learning_rate=4e-4,
        )[0],
        build_muon_pe_optimizer(
            model, learning_rate=1e-4, weight_decay=0.1,
            beta1=0.9, beta2=0.95, muon_lr=0.02,
            muon_momentum=0.95, muon_weight_decay=0.1,
            muon_ns_steps=2, muon_nesterov=True,
            muon_split_qkv=False, muon_batch_updates=False,
            nextlat_predictor=predictor, nextlat_learning_rate=4e-4,
        )[0],
    ):
        extra_ids = {id(p) for p in predictor.parameters()}
        extra_groups = [group for group in optimizer.param_groups
                        if any(id(p) in extra_ids for p in group["params"])]
        assert extra_groups
        assert {id(p) for group in extra_groups for p in group["params"]} == extra_ids
        assert all(group["base_lr"] == 4e-4 for group in extra_groups)
        assert all(not group.get("use_muon", False) for group in extra_groups)


def test_nextlat_cli_is_disabled_by_default() -> None:
    default = parse_args(["--data_dir", "/tmp/unused"])
    assert default.nextlat_weight == 0.0
    configured = parse_args(["--data_dir", "/tmp/unused", "--nextlat_weight", "0.1",
                             "--nextlat_learning_rate", "0.0004", "--nextlat_mlp_hidden_size", "32"])
    assert (configured.nextlat_weight, configured.nextlat_learning_rate,
            configured.nextlat_mlp_hidden_size) == (0.1, 4e-4, 32)
