"""Numerical settings shared by pretrained benchmark evaluators."""

import argparse


def add_dtype_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float32"), default="bfloat16",
        help="Model weight dtype (default: %(default)s). Token log probabilities use float32.",
    )


def weight_dtype(args: argparse.Namespace):
    import torch

    return {"bfloat16": torch.bfloat16, "float32": torch.float32}[args.dtype]


def metadata(args: argparse.Namespace) -> dict[str, str]:
    return {"dtype": args.dtype, "log_softmax_dtype": "float32"}


def require_matching_precision(args: argparse.Namespace, previous: dict) -> None:
    # Historical FP32 runs predate the separate log-softmax field.
    weights = previous.get("dtype")
    scoring = previous.get("log_softmax_dtype", weights)
    if weights != args.dtype or scoring != "float32":
        raise ValueError(
            f"Saved scores used {weights} weights and {scoring} log-softmax. "
            f"Expected {args.dtype} weights and float32 log-softmax. "
            "Use matching --dtype settings or regenerate the source scores."
        )
