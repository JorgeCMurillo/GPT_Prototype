# Auditing the other custom relation benchmarks

Run from the moonshotGPT repository with a fresh output path.

```bash
python -m diagnostics.custom_benchmark_audit \
  --output-dir runs/research/custom_benchmark_audit/my_run
```

The default is all four suites. For a smaller run use `--suite spatial`,
`--suite spatial_everyday_scenes`, `--suite quantitative_properties` or
`--suite temporal_relations_pilot`.
The defaults are 25 scenes per draw where available, 500 draws, 2,000 bootstrap
replicates and seed 42. Use `--sample`, `--repeats`, `--bootstraps` and `--seed`
to change them. The local babylm environment includes spaCy and en_core_web_sm,
scikit-learn, threadpoolctl and NumPy. The command uses the CPU. It does not
call an LM, write to source datasets or reuse checkpoint predictions.

[Current findings](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/custom_benchmark_audit/v2/findings.md) ·
[Full results](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/custom_benchmark_audit/v2/report.md) ·
[Shared physical audit methods](../../data/physical_relations_pilot/benchmark_audit/README.md)

## Inputs and design groups

- **Quantitative properties** uses the existing loader and current releases,
  including static v2, the expanded comparison chains and separate determinacy
  set. Scene groups are the original cluster, setting × transformation, operation
  × actor family or basic chain design as appropriate. Rotations, quantities and
  wording variants stay within a scene. The additive number variants include the
  original amount/offset condition. They and the five matched control blocks
  remain separate. The audit validates the stored control texts against the
  existing control builders.
- **Spatial** uses the verified neutral-probe snapshot of the shortened v2
  six-category selection. It reads C1, C2, T1, T2 and the *original* keys.
  C0 is unlabeled and excluded. The front/behind and minimal-cardinal
  supplements are separate. Each axis is analyzed independently. Cases group
  wordings, distances and substitutions. Close/far uses settings and closer/farther
  uses movement families as in the composite. No earlier versions, definitions,
  observer-turn probes or training sets are pooled into the selection.
- **Everyday scenes** uses the candidate binary probes, keeping the seven
  spatial relations as families. The derived true/false export repeats the same
  situations and is excluded.
- **Temporal relations** uses scenario groups from the binary
  release. Boundary sets are separate diagnostics. For each triplet of three
  contexts with different correct answers, all three unordered pairs of contexts
  are compared against the two corresponding targets. These are dependent
  comparisons within the original scenario, with two-way chance of 50%.
  They cannot be interpreted as three-way accuracy.

Each input JSONL is checked against its release manifest. The per-set
decision files keep the source ID and original text order. `key1` and `key2`
specify the correct target. The scoring code applies these keys after building
all four scores. No ordering, outcome or author metadata goes into a predictor.

## Probes and interpretation

The [base probes](../../data/physical_relations_pilot/benchmark_audit/README.md)
supply lexical, length, subject, entity order, negation, comparative and
verb-distance checks. The physical can/cannot probe is omitted. When the
changed tokens are relation words, entity-based rules abstain and subject
overlap uses the full target. The within-sentence verb check is diagnostic
only. Additional probes are intentionally limited.

| Probe | Text available and decision |
|---|---|
| first_relation, last_relation | Prefer a target repeating the first or last recognized relation word in the context. |
| raw_magnitude | Compare the first two digit values, treating a clock time by its hour. Prefer a matching directional or comparative word. Ignore units, names, events, midnight and reference frames. |
| initial_counts | Compare explicit owner counts in the target's order. Recognize “has” and “starts with” and digits or zero through twenty. Ignore later operations. |
| equal_word | Match the presence of same, equal or equally. |
| motion_cue | Map the last recognized cue to a direction or distance word, including toward → closer and short → close. |
| schedule_cue | Map the last recognized scheduling word to an outcome, including delayed → after and extended → longer. |

The cue lists are fixed in [rules.py](rules.py). Some of these rules encode
part of the intended skill. Accurate count comparison on explicit counts is
a positive control. Inspect changed-state cases before inferring an artifact.

Logistic regression and a depth-three tree combine directional rule preferences
with mirrored alternatives and equal total training weight per scene.
Training is separate per set and axis. All scenes that share a verbatim context
are joined transitively into one split group. The audit uses up to five grouped
folds and skips learned estimates with only one group. A shared target alone
does not link scenes. No claim is made about generalizing to unseen answer
wording or to other axes. The cross-validation groups can be larger than the
declared scenes used in the descriptive bootstrap.

## Reading an output directory

- `report.md` links to a table per set. Accuracy and inverse accuracy condition
  on decisive judgments. Half credit counts ties and unavailable judgments as
  0.5. Both is the number of pairs correct twice over pairs decided twice.
  The audit does not replace the original hierarchy or official scoring.
- `pairs/*.csv` gives original prompts, key order, held-out fold, connected
  component and directional results. In `completion_choice.RULE.1` and
  `.2`, the index denotes the context. In `context_sensitivity.RULE.1` and
  `.2` it denotes the target. Values are 1 correct, −1 incorrect, 0 tied and
  blank unavailable. A zero-coverage model has no decisive accuracy.
- `heuristics.csv` includes categories, families, skills and scenes. Skill
  denotes the source contrast or evidence type where there is no skill ID.
  Intervals are percentile resamples of covered scene means, conditional on
  the predictions. They can be misleading with few scenes or shared contexts.
- `diversity.csv` and `patterns.json` report unique unigram, bigram and POS
  sequence ratios plus template distributions. Each draw uses one distinct
  text per sampled scene. Compare like-sized draws and similar lengths.
- `scenes.csv` and `overlap.csv` report context nouns, verbs, source-derived
  topic tags and family overlap. Topic tags approximate settings or tasks.
  The template field uses source template IDs where available and otherwise
  the relation contrast. Compare scenes using both category and scene ID.
  Repeated controls and parallel axes intentionally overlap. No semantic
  clustering or duplicate removal is performed.
- `models.json` and `manifest.json` contain fitted trees, coefficients, held-out
  scenes, software versions, inputs and code hashes.

Run `python -m pytest -q tests/test_custom_benchmark_audit.py` in the same
environment to check adapters, balancing, fold isolation and order symmetry.

## Comparing generic and domain rules

After running the main audit, run the optional ablation once on that directory.

```bash
python -m diagnostics.custom_benchmark_audit.ablation \
  runs/research/custom_benchmark_audit/my_run
```

It reads the saved judgments, verifies that the scene folds are identical,
and writes `ablation/report.md`, `metrics.csv`, fold models and pair predictions
under a fresh `ablation/` directory. The generic models include only the
12 shared rules from the physical audit excluding the can/cannot test and
the separate within-sentence sensitivity check. Full models add the domain
probes. Cases with no context-disjoint split are skipped in both runs.

## Habituality-adverb shortcut audit

Motivated by Mischel's (1968) person–situation critique and Correspondent Inference
Theory, `habituality.py` checks whether temporal-habituality cues (`usually`,
`always`, `whenever`, `every evening`, etc.) or situational-pressure cues
(`required`, `assigned`, `on duty`) are unbalanced across contexts or act as
surface shortcuts in `social_properties`, `social_relations`, and `agent_properties`.

```bash
python -m diagnostics.custom_benchmark_audit.habituality --suite all
```

Pass `--output-dir runs/audits/habituality` to save `report.md`, `summary.json`,
and `asymmetric_pairs.csv`. Universal quantifiers like `"every answer"` are
distinguished from temporal-frequency phrases like `"every evening"`.
