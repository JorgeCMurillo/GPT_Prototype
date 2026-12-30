# Spatial relations

The [shortened v2 selection](qwen3_step19500_shortened_v2.json) contains **16,380 paired items**. Each of the six categories receives one sixth of the spatial score. The manifest specifies which examples count in each source folder.

| Category | Selected examples | Items |
| --- | --- | ---: |
| Above and below | [Applied height and movement](above_below_situation_probe/) | 2,304 |
| Left and right | [Fixed screen](left_right_situation_probe/) | 2,304 |
| North and south | [Map events on the north–south axis](cardinal_situation_probe/) | 648 |
| East and west | [Map events on the east–west axis](cardinal_situation_probe/) | 648 |
| Close and far | [Matched scenes](close_far_evidence_probe/matched_scenes/) | 1,152 |
| Closer and farther | [Movement](closer_farther_probe/), [nonnumeric evidence](closer_farther_probe/non_numeric/) and [event comparisons](closer_farther_probe/event_extension/) | 9,324 |

[Supplemental probes](supplemental/) have separate results. Related extensions such as [observer turns](cardinal_situation_probe/observer_turn/) stay beside their parent generators. Import scoring code from `data.spatial_relations.report`. Archived paths under `runs/` keep their original names.

The [above/below counterexamples](above_below_situation_probe/counterexamples/)
test whether a single object's final level can predict the answer. Report each
diagnostic set separately from the six-category score.

## Revised-wording evaluation

The additive [shortened v2 manifest](qwen3_step19500_shortened_v2.json) replaces
left/right with freshly evaluated v1.2 wording and both cardinal axes with
v1.4 wording, preserving the same six categories and weighting. The other
three category results are reused unchanged. Its
[overview](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/spatial_probe_results/spatial_benchmark/qwen3_359m_step19500_shortened_v2/evaluation_overview.md)
also reports the new minimal relation-first block and compact front/behind
separately. The original manifest and historical reports below remain unchanged.

## Original six-category report

This report combines **six selected situation categories**: above/below,
fixed-frame left/right, north/south, east/west, close/far, and closer/farther.
It uses saved Qwen3 359M step-19,500 **raw binary mean-token likelihood**
decisions, without PMI. It does not rerun inference or modify source results.

The versioned [manifest](qwen3_step19500.json) defines the exact input runs,
filters, balancing fields, clustering and exclusions. This is a selected
situation composite, not a pool of every historical spatial test. Definitions,
direct-label controls, observer-turn diagnostics, older probe versions and
unevaluated extensions are excluded. Close/far uses the existing matched-scene
applied subset; closer/farther uses the existing three-family movement macro.

## Weighting

1. Average paired-context accuracy within each declared wording cell of a
   scene/evidence combination. Each paired row has two binary judgments.
2. Average wording cells equally, then evidence formats equally within a scene.
3. Average scenes within each event family, then event families within a category.
4. Average the six relation categories equally, irrespective of row counts.

Both-contexts-correct follows the same hierarchy. This helps distinguish
consistent matched-pair success from a fixed answer preference that scores 50%.
Do not interpret 50% paired accuracy as successful spatial reasoning.

The manifest's wording cells balance length and entity orders in the directional
probes, list/number order in the cardinal probes, and contrast/length/entity order
in the movement probe. Numeric and nonnumeric evidence have equal weight even
where numeric renderings greatly outnumber nonnumeric ones. Regression tests
verify all six category estimates reproduce their existing balanced reports.

## Conditional cluster bootstrap

The default uses 20,000 replicates (seed 42) and percentile 95% intervals.
Within each fixed event-family stratum, sample the original number of scene
clusters with replacement. Keep both paired contexts, every evidence format,
entity substitution, numeric variant and wording/order variant attached.
Recompute the same balanced score in every replicate.

Structurally matched above/below and left/right cases share draws, as do the
matched north/south and east/west cases. Thus the axes are not treated as
independent case samples. Different source groups are sampled independently.
The source schemas must contain matching case sets and complete case/evidence
crossings. Duplicate selected pair identifiers, wrong row counts, incompatible
scoring reductions and mixed checkpoints are rejected. Source and metadata
hashes are included in the JSON output.

Important limitations:

- These hand-built cases are not random samples from all spatial reasoning.
  The interval describes **sensitivity to resampling the covered scenes**,
  conditional on these families, templates, model and scoring method.
- Close/far has six setting clusters, not 192 independent name/object scenes.
  Those settings reuse the same spatial geometry; its interval measures setting
  variation, not new-structure generalization.
- Closer/farther has one structural cluster per fixed family. Numbers, names,
  units and repeated cross-family comparisons are variants, not new structures.
  All its strata are singletons: scene uncertainty is **not estimable**. It
  contributes its fixed point score to the composite bootstrap. The JSON retains
  the resulting degenerate resampling range and an `all_strata_singleton` flag;
  the Markdown table says “Not estimable” rather than presenting that as precision.
- Some cardinal families also have singleton strata. These stay fixed, so the
  overall interval does not estimate uncertainty from novel cases in them.
- Constant cluster scores can give zero-width intervals, e.g. always choosing
  north gives exactly 50% on every matched pair. This is not certainty about
  competence. Adding copies or paraphrases does not create independent evidence.

Use the composite as a descriptive summary alongside category and paired-success
scores. More genuinely distinct scene structures are needed for broader CIs.

## Run

From the repository root (Python with NumPy):

```bash
python data/spatial_relations/report.py \
  --output-dir runs/research/bos_aligned_proto/spatial_benchmark/qwen3_359m_step19500_v1
python -m pytest tests/test_spatial_benchmark_report.py -q
```

Outputs: `summary.json` (provenance, counts, family/category/composite intervals,
warnings) and `report.md`. Optional `--categories above_below left_right
north_south east_west` produces a directional-only score. To use a different
checkpoint, copy the manifest and replace its source and metadata paths; do not
mix checkpoints. `--bootstrap`, `--seed`, `--manifest`, and `--root` are configurable.

## Token-Length Preference Diagnostic

`length_diagnostic.py` uses the same saved-run manifest to relate **conditional
answer token counts** to binary answer choices. It reports point-biserial
correlation (ordinary Pearson between `length1 - length2` and `answer1_chosen`),
plus a benchmark-weighted version, shorter-answer choice rates, and accuracy
when the correct answer is shorter, longer, or equal in length. Mean-token and
summed-token scoring are reconstructed without model inference. Conditional
token arrays/counts are used; standalone target counts can differ at the boundary.

```bash
python data/spatial_relations/length_diagnostic.py \
  --output-dir runs/research/bos_aligned_proto/spatial_benchmark/qwen3_359m_step19500_length_diagnostic_v1
python -m pytest tests/test_spatial_length_diagnostic.py -q
```

Outputs include `report.md`, `summary.json`, a per-comparison JSONL audit trail,
`by_length_gap.csv`, and `choice_by_length_gap.png`. Source hashes are recorded.
Ties are excluded from binary-choice correlation and shorter-choice percentages
but count as incorrect for accuracy. An undefined correlation is **not zero**.

These estimates are descriptive, not causal. In this checkpoint's saved set,
only closer/farther versus unchanged comparisons have unequal lengths (10 vs
13 tokens). All other contrasts are token-length matched. Within the unequal
contrasts, length and answer identity are inseparable. The informative scene
strata are singletons, so the report marks length-association confidence
intervals **not estimable**, rather than turning duplicated templates into
artificially tight uncertainty. Where available, intervals use the same
stratified scene-cluster resampling with shared-axis draws as the composite.

Pooled correlations can be driven by category/contrast composition, and their
sign need not match the shorter-choice majority. Use the category/contrast
tables and direct shorter-choice rates when interpreting the result. The newly
generated front/behind and shortened left/right texts are not substituted for
the historical inputs that were actually scored.
