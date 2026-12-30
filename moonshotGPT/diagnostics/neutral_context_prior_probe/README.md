# Cross-suite neutral-context (`C0`) & BOS answer-prior probe

This additive probe extends the `C0` neutral-context prior diagnostic (originating in
[spatial_neutral_context_probe](../../data/spatial_relations/supplemental/spatial_neutral_context_probe/README.md) and
[ANSWER_PRIORS.md](../../data/spatial_relations/ANSWER_PRIORS.md)) across all **19 non-spatial custom
benchmark releases** (**8,303 pairs**).

Original contexts, targets, answer keys, and release manifests are never modified.

## What it measures

For every pair `(C1, C2, T1, T2)`, target strings are canonically ordered alphabetically
`(canonical_T1, canonical_T2)` so sign flips never cancel across repeated target pairs. The
probe supports two context-uninformative baselines:

1. **Matched neutral context (`neutral_c0`):** `b0 = log P(T1 | C0) - log P(T2 | C0)` (reported
   in both summed nats and mean nats/token, alongside `mean |b0|` so opposing preferences remain visible).
2. **Context-free BOS prior (`bos_only`):** `b_bos = log P(T1 | BOS) - log P(T2 | BOS)` over the
   deduplicated target inventory (`generated/bos_targets.jsonl`).

## Neutralization rules (`neutral_c0_v0_1`)

- **`shared_setup_sentence`:** When both `C1` and `C2` contain at least two sentences and begin
  with an identical prefix of one or more complete sentences (leaving at least one differing
  sentence in both contexts, at least 4 words in the prefix, no unresolved personal pronouns, and
  not in a determinacy suite where omitting a premise entails underdetermination), that verbatim
  shared prefix is used as `Context0`. Because both opposing contexts start identically with it,
  it cannot entail either target over the other.
- **`generic_neutral_frame`:** Otherwise, `Context0` uses the fixed uninformative frame
  `"Consider the following situation."` so no asymmetric entity order or cue word is introduced.

Every row sets `correct_target_for_context0: null` and `manual_review_status: "pending"`.

## Regenerate, evaluate, and report

Run from `moonshotGPT/`:

```bash
# Regenerate probe snapshot and manifest
python diagnostics/neutral_context_prior_probe/generate.py
python -m pytest -q tests/test_neutral_context_prior_probe.py

# Score a local checkpoint on C0 and/or BOS priors (GPU or CPU)
python scripts/evaluate_neutral_priors.py \
  --model /path/to/local/model \
  --out-dir runs/research/neutral_priors/my_model_v1 \
  --mode both

# Re-aggregate saved sequence scores without GPU inference
python diagnostics/neutral_context_prior_probe/report.py \
  --scores runs/research/neutral_priors/my_model_v1/neutral_c0_scores.jsonl \
  --mode neutral_c0 \
  --output-dir runs/research/neutral_priors/my_model_v1_report
```

## Generated files

- `generated/neutral_probes.jsonl.gz`: all 8,303 matched rows with `Context0`, canonicalized
  targets, original keys, and rule labels.
- `generated/bos_targets.jsonl`: deduplicated unique target sentences across all 19 suites.
- `generated/review_examples.md`: rule counts per suite and representative examples.
- `generated/manifest.json`: counts, source SHA-256 hashes, and decompressed output SHA-256.
