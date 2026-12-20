# Context-free answer-prior diagnostic

`scripts/analyze_spatial_answer_priors.py` measures the trained checkpoint's
default preference between each exact T1/T2 answer pair, with the scenario
removed. It does not apply PMI or change the benchmark's scored results.

The preferred report canonically orders each pair's full answer strings
alphabetically (case-insensitive, with exact spelling breaking ties).
T1 is the earlier string and T2 the later string, independently of their
original order or which answer is correct. The default bias is
`b = log P(T1 | evaluator BOS) - log P(T2 | evaluator BOS)`, using summed
token log likelihood, in nats. Positive favors canonical T1.
For a target with n tokens, we separately report
`u(T) = log P(T | evaluator BOS) / n` and `b_mean = u(T1) - u(T2)`
in nats/token. Full answers are scored as written, without an added
leading space or EOS. The mean averages all target-token log probabilities,
including punctuation. This differs from a bare relation-word prior or a
neutral-prefix/answer-bridge prior.

The script uses the same six-category source selection and hierarchical
weights as `qwen3_step19500_shortened_v2.json`. Averages are computed over
the pair scores, not by scoring an averaged answer. Repeated contexts do not
cause repeated model inference: each exact answer string is scored once.

The main output reports mean scores for T1 and T2, signed gaps, which target
wins, and agreement between prior-only and scenario-conditioned choices.
Candidate labels T1/T2 are not supplied to the model; a preference for the
answer stored in T1 is not evidence of a prompt-position or label bias.
Entity-order inversions can also change the relation word assigned to T1.
The relation-word winner table therefore complements the candidate-slot table.

The report includes separate supplements for compact front/behind events and
minimal cardinal movement scenes (excluding explicit-persistence variants
and static/turn controls). These never enter the six-category overall.

```bash
CUDA_VISIBLE_DEVICES=1 /home/jorge/miniconda3/envs/babylm/bin/python \
  scripts/analyze_spatial_answer_priors.py \
  --output-dir runs/research/bos_aligned_proto/spatial_benchmark/NEW_PRIOR_RUN
python -m pytest tests/test_spatial_answer_priors.py -q
python scripts/canonicalize_spatial_answer_priors.py \
  --input-dir runs/research/bos_aligned_proto/spatial_benchmark/NEW_PRIOR_RUN \
  --output-dir runs/research/bos_aligned_proto/spatial_benchmark/NEW_CANONICAL_RUN
```

The model path comes from the validated saved-run metadata. The command
requires CUDA, local checkpoint weights and the selected per-item/token-score
files; compact published snapshots alone do not suffice. Existing output
directories are rejected to preserve prior runs. Canonicalization uses saved
priors and does not require CUDA or another inference run. It remaps gold and
model choices consistently, preserves original labels in the judgment audit,
and assigns a stable ID to each exact unordered answer pair. Original datasets
and evaluation results are not edited.

Outputs:

- `answer_priors.jsonl`: each unique sentence, token IDs, token log likelihoods,
  and mean/summed prior scores.
- `target_pair_priors.csv`: each exact ordered answer pair, both scores,
  token counts, signed gaps, winning answer, usage counts and category weight.
- `comparison_priors.jsonl`: full benchmark-weighted judgment audit.
- `summary.json` and `report.md`: aggregate results and input provenance.

`normalized_t1_share` is sigmoid of the pair's score difference. Under mean
scoring this is a relative geometric-mean score share, not a calibrated
probability of choosing T1. Under summed scoring it is the relative likelihood
of the two scored strings. Neither should be confused with the fraction of
answer pairs for which T1 has the higher score. Averaging signed margins can
cancel large preferences in opposing directions.

Qwen3 359M step-19,500 alphabetically ordered results:
report (local file `runs/research/bos_aligned_proto/spatial_benchmark/qwen3_359m_step19500_answer_priors_alphabetical_v2/report.md`)
and per-pair CSV (local file `runs/research/bos_aligned_proto/spatial_benchmark/qwen3_359m_step19500_answer_priors_alphabetical_v2/target_pair_priors.csv`).
The six-category average is `b = +0.3768` nats and `b_mean = +0.1026`
nats/token. Canonical T1 wins 63.89% under sum scoring and 68.75% under
mean scoring, using the benchmark's hierarchical weights.
Alphabetization prevents sign flips for the same exact answer pair, but
different pairs may still have opposing preferences. These are averages of
pairwise log ratios, not log ratios of averaged probabilities.

The original, noncanonical
report (local file `runs/research/bos_aligned_proto/spatial_benchmark/qwen3_359m_step19500_answer_priors_v1/report.md`)
is retained for provenance; its T1/T2 labels follow dataset order.
The six-category set has 204 unique answer strings / 120 ordered pair forms;
including supplements gives 216 strings / 126 pair forms. In that original
ordering, mean prior scores
average -4.3218 for T1 and -4.3224 for T2 (nats/token), with a signed difference
of +0.0006. T1 nevertheless wins 67.36% of benchmark-weighted comparisons.
The weighted absolute gap is 0.1420 nats/token: a near-zero signed average is
not an absence of answer-form preferences.

No binomial CI is attached to these deterministic fixed-inventory summaries.
The number of repeated judgments is not the number of independent answers or
independent scene structures. Changing the prefix, tokenizer, answer wording,
reduction or weighting may change the measured prior.
