# Physical benchmark design checks

[Linguistic diversity](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_heuristic_audit/all5_v0_3_wording/linguistic/report.md) · [Shortcut results](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_heuristic_audit/all5_v0_3_wording/report.md) · [Earlier Physical Relations methods](../../data/physical_relations_pilot/benchmark_audit/README.md) · [Earlier cross-domain tests](../custom_benchmark_audit/README.md)

## Physical Dynamics

Run `python -m diagnostics.physical_heuristic_audit.dynamics --output-dir runs/audits/dynamics` from `moonshotGPT/` to score v0.3 and v0.4 together. The [comparison](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_heuristic_audit/dynamics_v0_4/report.md) covers both FD17 and FD20. The script checks the release hashes and reproduces the original grid assertions.

## Physical Interactions and Physical Relations

Run from moonshotGPT with a fresh output directory. The first command includes the Physical Interactions linguistic checks in `linguistic/` and reuses the parsed texts. The second command is a separate exploratory check on two-clause thermal outcomes. It reads the saved prompts and writes thermal_order.csv. It leaves the source drafts unchanged.

```bash
PYTHON=python
OUT=runs/research/physical_heuristic_audit/my_run
"$PYTHON" -m diagnostics.physical_heuristic_audit --output-dir "$OUT"
"$PYTHON" -m diagnostics.physical_heuristic_audit.thermal_order "$OUT"
"$PYTHON" -m pytest -q data/physical_interactions_pilot/test_generate_and_report.py tests/test_physical_linguistic.py tests/test_physical_heuristic_audit.py data/physical_relations_pilot/test_benchmark_audit.py tests/test_custom_benchmark_audit.py
```

## Detecting associations beyond fixed word lists

The [learned cue baseline](learned_cues.py) uses the same held-out folds as the other models, separately for each interaction family. It compares words and adjacent word pairs in the two contexts and in the two outcomes. Only terms that differ between options vote in training. A context term earns a positive vote with terms in its matched outcome and a negative vote with terms in the alternative. Each connected group of scenes contributes at most one vote per association. Opposing votes within a group cancel regardless of variant count.

Each fold keeps associations with at least two net training-group votes in either direction. For each context and outcome, the baseline adds the signed votes for all present associations. Four compatibility scores support both scoring axes. The model sees neither option position nor gold labels for held-out predictions. It runs separately from the original logistic and tree models. The audit gives half credit to ties for comparability. Check coverage before interpreting that score. A correct association could express genuine everyday knowledge.

- [Review queue](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_heuristic_audit/all5_v0_3_wording/review_queue.csv) lists parent successes followed by a control error or an undecided control. The same link can appear for multiple models and axes.
- [Control checks](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_heuristic_audit/all5_v0_3_wording/control_checks.json) includes per-cell decisions for each four-way comparison and totals for every control type. Each of the eight decisions must be correct for the strict test.
- `models.json` contains the signed training counts under each family’s `learned_cues` field. The fold column of each family CSV selects the matching table. The `heuristics.csv` skill and sub-scenario slices include scores and coverage for this baseline.
- Inspect the flagged texts together and check the initial conditions, the time of the outcome and whether the alternative can also hold. Use these results to select examples for review. The examples used to design a control provide exploratory evidence, even with held-out folds.

## Linguistic checks during drafting

For just the language report, run this from the repository root with a fresh output path.

```bash
python -m diagnostics.physical_heuristic_audit.linguistic \
  --family thermal_interactions --skill heat_flow_and_equilibrium \
  --output-dir runs/research/physical_heuristic_audit/heat_wording
```

Omit `--skill` for the family and all its drafted skills. Omit both filters
to scan every interaction draft. Use the exact skill ID from a Markdown
heading. The selected draft must have a current pair count and valid control
links. No model checkpoint or GPU is needed.

- **Lexical diversity** measures distinct lowercased unigrams and bigrams.
  The example list highlights repeated phrases of four to eight words.
- **Syntactic diversity** measures distinct part-of-speech trigrams and full
  POS sequences using spaCy `en_core_web_sm`. Review recurring structures in
  context before deciding whether to reword them.

Each family and skill is sampled separately. The defaults are `--sample 25`
scenes without replacement per draw, `--repeats 500`, and `--seed 42`. Smaller
groups use every available scene. Each draw picks one distinct text per
scene, separately for contexts and targets. Each score averages the ratio of
distinct sequences to total sequences. Punctuation and whitespace are omitted.
Sequences stay within a text. Matched controls are excluded throughout.

Read `report.md` for the summary and `diversity.csv` for the underlying scores.
Compare similar lengths and scene counts. A small group can have high ratios
even with minimal variation. There is no pass threshold. In `repetitions.csv`,
a blank skill ID denotes the family as a whole. Patterns are counted once per
scene across both alternatives. Shorter phrases occurring within longer ones
in exactly the same scenes are suppressed. Each pattern lists one witness ID
per scene and up to three example texts. The manifest records input hashes,
parser version and sampling settings. These checks leave drafts, answer keys
and benchmark weights unchanged.

## Inputs and independence

Physical Relations uses the validated release loader and checks manifest hashes. The fit mention-order diagnostic reuses fit scenes and stays separate. Physical Interactions reads one Markdown draft per family, checks the declared totals, requires one same-scene parent per control and assumes the draft convention C1–T1 and C2–T2. The CSV exports preserve the texts and keys. This checks structure without validating every physical judgment. Each family has its own fitted models. The audit reads the current draft contents, including partially written families.

The [base rules](../../data/physical_relations_pilot/benchmark_audit/heuristic_solvability.py) see both contexts and both targets. All four compatibility scores are constructed before applying the answer key. Context sensitivity chooses a context per target. Completion choice chooses a target per context. Generic features are first and last mention, order of exchanged tokens, unigram and bigram overlap, negation, comparison direction, nearest verb, subject overlap, final clause, adjective–outcome polarity and length. The original smaller-number clearance test appears in the full relations model. The sentence-bounded verb test is diagnostic only.

## Added word associations

[The fixed word lists](rules.py) look for the last recognized cue in the context and the first outcome in each target. When both context alternatives contain both changed target labels, the rule takes the closest cue to that candidate's first occurrence instead. A missing cue or outcome, or conflicting nearest cues, causes abstention. Equal scores tie. These rules ignore intervening events, syntax and negation. The equal-word rule separately compares the presence of equal, equally or same.

| Scope | Associations tested |
|---|---|
| Relations | Wider → passes, attached → moves, removal → smaller, heavy → down |
| Interactions | Light, small or hard push → faster, push → away, reverse forward/backward, soft → gentle, slick → farther or slipping, hot → warming and the reverse inference |
| Follow-up only | Temperature order uses the last temperature cue and first change word, or the last change and first temperature word. It ignores labels. It was added after inspecting the thermal results and is excluded from both fitted models. |

Some rules directly express parts of the intended task. Individual successes identify examples to inspect. The dictionaries were authored with access to the drafts, so the results are exploratory.

## Reading the outputs

- report.md compares logistic regression and a depth-three decision tree, using the existing mirrored-order [training procedure](../../data/physical_relations_pilot/benchmark_audit/learned.py). Training scenes have equal total weight. The generic and expanded fits use the same grouped folds, up to five. Linked variants, matching scene IDs and verbatim shared contexts stay together within each dataset. Target wording and similar constructions can recur. models.json records the fits.
- heuristics.csv includes unweighted accuracy on decisive judgments, coverage, inverse accuracy, pair counts, half credit and weighted metrics. Weighted correct gives undecided choices zero. Weighted half gives them 0.5. Weights use each dataset's scene hierarchy, normalized within the reported slice. Controls share scene weight. These are diagnostic scores. There is no pooled score across unfinished families.
- pairs/*.csv gives prompts, split groups, weights and decisions. A 1 means correct, −1 wrong, 0 tied and blank unavailable. Columns end in the context index for completion choice and target index for context sensitivity.
- matched.csv counts original–control links for the interaction drafts and target clause reversals in Support and Coupling. A link survives only if both directions are correct on both variants. A parent can recur. Counts are descriptive.
- The [thermal check](thermal_order.py) compares each source with its saved target-clause control once. For older snapshots without controls it generates reversals in memory. The draft loader checks that both contexts stay fixed and both targets reverse exactly. Each original carries `target_clause_order=original`. Its counterpart has `control=target_clause_order`, `target_clause_order=reversed` and a direct match to the exact wording, including the passive and synonym variants. The report compares all four judgments per link. No new scene weight is assigned.
