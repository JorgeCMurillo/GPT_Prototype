import argparse

import pytest
import torch

from data.spatial_relations.supplemental.spatial_everyday_scenes.prompt_scoring import _conditional_target_token_logps
from evaluation import ewok, precision


def parse(*argv):
    parser = argparse.ArgumentParser()
    precision.add_dtype_argument(parser)
    return parser.parse_args(argv)


def test_precision_defaults_and_reuse():
    args = parse()
    assert precision.weight_dtype(args) is torch.bfloat16
    assert precision.metadata(args) == {"dtype": "bfloat16", "log_softmax_dtype": "float32"}
    precision.require_matching_precision(args, precision.metadata(args))
    for previous in ({"dtype": "float32"}, {"dtype": "bfloat16"},
                     {"dtype": "bfloat16", "log_softmax_dtype": "bfloat16"}):
        with pytest.raises(ValueError, match="matching --dtype"):
            precision.require_matching_precision(args, previous)


def test_legacy_float32_runs():
    args = parse("--dtype", "float32")
    assert precision.weight_dtype(args) is torch.float32
    precision.require_matching_precision(args, {"dtype": "float32"})
    with pytest.raises(ValueError):
        precision.require_matching_precision(args, precision.metadata(parse()))


class Tokenizer:
    bos_token_id = 0
    pad_token_id = 0

    def encode(self, text, **kwargs):
        return [int(token) for token in text.split()]

    def __call__(self, texts, **kwargs):
        rows = [torch.tensor(self.encode(t)) for t in texts]
        ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
        return argparse.Namespace(input_ids=ids, attention_mask=ids.ne(0).long())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_log_softmax_runs_in_float32_before_target_selection(dtype):
    logits = torch.tensor([0.2, -0.1, 0.7, 0.3], dtype=dtype)

    def model(input_ids, attention_mask):
        return {"logits": logits.expand(*input_ids.shape, -1)}

    expected = logits.float().log_softmax(-1)
    contexts, targets = ["1", "2 1"], ["2 3", "3"]
    tokenizer = Tokenizer()
    raw = ewok.per_token_conditional_log_likelihood(model, tokenizer, contexts, targets, device="cpu")
    bos = ewok.per_token_unconditional_log_likelihood(model, tokenizer, targets, device="cpu")
    prompted = _conditional_target_token_logps(
        model, tokenizer, prefixes=contexts, targets=targets,
        answer_separator=" ", batch_size=2, device="cpu",
    )
    for scores in (raw, bos, prompted):
        torch.testing.assert_close(scores[0], expected[[2, 3]])
        torch.testing.assert_close(scores[1], expected[[3]])
