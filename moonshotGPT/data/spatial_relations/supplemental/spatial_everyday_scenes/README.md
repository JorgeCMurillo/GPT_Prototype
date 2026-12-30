# Everyday spatial scenes, first batch

Version 1.1 removes the repeated viewing-direction phrase from all five
left/right pairs. Their context wording and reference-frame metadata change;
scene IDs, targets, and answer keys are preserved. All exports are regenerated.

35 manually drafted matched scene pairs: five each for above/below, left/right,
north/south, east/west, close/far, closer/farther, and front/behind. Settings cover
homes, schools, parks, woods, driving, and walking. Shelf scenes use only bottom,
middle, and top. This is an additive candidate dataset for review.

Start with [the complete readable review sheet](generated/review_examples.md).

## Files

- `generate.py`: curated scenes, explanations, and deterministic export code.
- `generated/probes.jsonl` and `probes.csv`: 35 C1/C2/T1/T2 rows with explicit gold keys.
- `generated/true_false.jsonl`: all four context/statement combinations per pair;
  140 judgments, balanced at 70 True and 70 False, with separate prompt/completion fields.
- `true_false_prompt.txt`: the existing statement-support True/False prompt format.
- `generated/review_examples.md`: all contexts, targets, event families, and gold rationales.
- `generated/manifest.json`: counts, validation scope, and artifact hashes.

Regenerate from the repository directory:

```bash
python data/spatial_relations/supplemental/spatial_everyday_scenes/generate.py
```

## Structure and interpretation

Each pair has two opposing contexts and two fixed target sentences. In this
batch, C1 supports T1 and contradicts T2; C2 supports T2 and contradicts T1.
Use the explicit `correct_target_for_context1/2` fields when scoring. The
same fields can accommodate future pairs whose answers stay unchanged.

Targets describe the final state after all events. Left/right assumes one shared
fixed viewpoint throughout each scene (`reference_frame: implicit_fixed_view`).
No observer turns or person-relative left/right are involved, so the viewpoint
is not restated in each context. Front/behind uses the reference person's facing,
which is fixed throughout each event. Cardinal directions are independent of
facing. Unmentioned facts persist; stationary references are explicit in motion
scenes where needed. Close/far follows the existing qualitative endpoint-placement
convention (at someone's feet versus the opposite end of a large setting), not
a numerical distance threshold. No Unknown labels or neutral C0 contexts are included.

These are everyday descriptions of familiar event families, not exact text or
coordinate matches to every original case. Some evidence formats differ from
the original shelf/slot/map renderings; equal empirical difficulty is not assumed.
The no-crossing shelf and desk pairs preserve movement direction across answers.
The simple cardinal approach pairs instead preserve approaching without reaching.
Close/far deliberately reuses a shared event structure across five settings.
The both-moving distance pair uses approaching/separating walkers.

The 35 scene IDs are not 35 independent reasoning families. `event_family`
identifies shared structure; `template_id` identifies the particular scene
description. Keep all four derived judgments and future name/wording variants
within their `split_group_id`. For evaluation of transfer to unseen structures,
hold out whole families; for transfer to settings, hold out settings. Related
families across axes and earlier datasets also need to be accounted for when
constructing a split. All rows currently have `split: unassigned`.

## Scoring and training use

The pair format supports ordinary full-target completion scoring and scoring
each statement using log P(" True") minus log P(" False"). The prompt retains
the existing final newline and each label completion has a leading space.
Preserve those boundaries for comparisons with earlier results; use complete
label-sequence probabilities if the tokenizer splits a label into multiple tokens.
No chat template or option-order randomization is applied to these exports.

The JSONL is prepared data, not a training run. If used for supervised training,
mask the prompt from the loss and use the trainer's chosen EOS convention;
there is no EOS token string in the exported completion. The 140 judgments
are dependent views of 35 pairs. Do not split them randomly across train/test.

The existing dataset-specific evaluator CLI may require an adapter to load this
new directory; no evaluator registration, model evaluation, or fine-tuning is
performed here. Generation checks structure, counts, uniqueness, label balance,
and grouping. Gold rationales provide the semantic audit trail. User review is
pending, including qualitative close/far judgments.

## Baseline evaluation

After the user accepted v1.1, Qwen3 359M step 19,500 was evaluated on physical
GPU 1 in float32. See the baseline report (local file `runs/research/bos_aligned_proto/spatial_everyday_baseline/qwen3_359m_step19500_v1_1_20260925/report.md`).
Generation-time manifests retain their original pending/not-scored fields;
the evaluation directory records user acceptance and snapshots the exact inputs.

Raw mean-token target choice: 31/70 (44.29%); raw fixed-target context choice:
37/70 (52.86%). True/False-margin target ranking: 36/70 (51.43%); fixed-target
context choice: 39/70 (55.71%). Absolute True/False accuracy is 70/140 (50%),
with 134 True predictions and six False predictions. Token-level scores,
signed margins, per-category results, and output-reconstruction validation are saved.

The dedicated runner is `scripts/eval_everyday_spatial_baseline.py`; it accepts
`--model`, `--output-dir`, `--batch-size`, and `--dtype`. It requires CUDA, an
explicit checkpoint and a new output directory. Weights default to BF16 and
log-softmax uses FP32. Pass `--dtype float32` to match the earlier baseline.
