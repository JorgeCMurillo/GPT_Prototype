# Physical relations diversity and artifact audit

The audit reads the active manifests and validated pairs through the shared
benchmark loader. It writes a separate report and leaves benchmark inputs,
judgments and official scoring weights untouched. It never runs LM inference.

## Run locally

From the moonshotGPT repository directory, choose a new output directory.

```bash
python -m data.physical_relations_pilot.benchmark_audit \
  --output-dir runs/research/physical_relations/my_audit
```

Use `--category fit`, `--category size` or `--category support_and_coupling`
to run a single category. Defaults are all categories, `--seed 42`,
`--sample 25`, `--repeats 500` and `--bootstraps 2000`. The local babylm
environment provides NumPy, scikit-learn, threadpoolctl, spaCy and the
`en_core_web_sm` English pipeline. No download or GPU is required.
The [first run](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_relations/benchmark_audit_v1/report.md)
records exact package versions, input hashes, code hashes and sampling settings
in its [manifest](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_relations/benchmark_audit_v1/manifest.json).

## How to review a result

1. Open `report.md`. Read coverage alongside accuracy. A good rule on a tiny
   subset may be a useful probe, even if its overall effect is small.
2. Use `heuristics.csv` to filter by category, family, skill, scene, or
   control. Fit has no separate skill field. Control rows group by one label
   at a time. For an exact matched comparison, use the pair links in the source.
3. Open the category's `review_*.md` for pair IDs, then filter `pairs.csv`
   by axis, rule and ID to inspect the actual contexts, alternatives and
   direction-level predictions. An empty cell means unavailable, 0 a tie,
   1 correct and −1 wrong. Partial decisions include one tie or abstention.
4. Check `scenes.csv`, `overlap.csv`, `diversity.csv` and `patterns.json`
   for topic or wording concentration. `models.json` contains each held-out
   fold's scenes, logistic coefficients and tree. Fold numbering starts at zero.

## Diversity and topics

Each draw samples up to 25 scene IDs without replacement and one distinct text
uniformly per scene. Contexts and targets are analyzed separately. The audit
averages the ratio of distinct sequences to total sequences per draw, without
crossing text boundaries. Tokens are lowercased spaCy tokens excluding spaces
and punctuation. POS trigrams use coarse tags. Full POS counts each whole tag
sequence once per text. Sequences can cross sentence boundaries within a text.
Compare similar sample sizes and lengths. Exact duplicates inside a scene
do not add weight. A singleton scene has no between-scene variation.

The pattern file also reports frequent full POS sequences by scene count and
target template entropy in bits. For entropy, each scene has equal weight and
each pair variant divides its scene's weight equally. Template labels vary
between categories, so compare them within a category first.

[topics.txt](topics.txt) assigns a provisional primary everyday topic per scene.
The labels describe subject matter, including objects and activities, and
occasionally infer a setting. They are independent of the physical skill.
Review tags when adding scenes. The audit flags missing labels as unassigned.
For each scene it unions context noun and verb lemmas across variants, removing
stop words, single letters, nonalphabetic tokens and recognized person names.
These are approximate inventories. Nouns can include dimensions and materials,
and parser errors are possible. Mechanisms use the skill ID or the fit rule.
Each unordered pair of distinct scenes has separate Jaccard overlap for nouns,
verbs and mechanisms, plus shared terms and topic agreement. An empty union
has no score. These are review aids. No semantic clustering or automatic
deduplication occurs.

## What each rule sees

The tests see both contexts and both targets. They have access to contrastive
information unavailable to a single-prompt model. The four text scores produce
two fixed-context target choices and two fixed-target context choices.
The rules receive no IDs, annotations or answer fields. For text matching,
lowercase runs of letters or digits are tokens. Parsed features use spaCy.

| Rule | Preference |
|---|---|
| first_mention, last_mention | The first differing target label matches the earliest or latest occurrence of either label in the context. Both labels must appear in both contexts. |
| entity_order | Match the order of the two exchanged tokens in an exact two-position swap in both contexts and targets. This ignores unchanged earlier mentions. |
| unigram_overlap, bigram_overlap | More shared tokens or adjacent token pairs, with multiplicity. |
| negation_match | Same presence or absence of an explicit negation marker. |
| comparative_match | Match net direction in a small lexicon of comparatives. |
| smaller_number | Associate the smaller changed numeral with can and the larger with cannot. Rotations count in the full slice. |
| nearest_verb | Choose the differing label with the shortest token distance to any verb, including across sentences. |
| verb_in_sentence | Repeat the distance check within sentence boundaries. This follow-up is excluded from the learned features. |
| subject_overlap | Prefer a label in a subject subtree. Otherwise count target overlap with subject content words. |
| final_clause | Count overlap after the last punctuation or conjunction boundary used by the rule. |
| adjective_outcome | Match coarse adjective polarity to outcome polarity using fixed word lists. |
| shorter_text | Prefer the shorter candidate on the scoring axis. |

Label rules detect a single substituted token or two exchanged tokens, so they
can miss multiword entities. These deliberately simple approximations can also
pick up genuine physical information. High accuracy identifies a candidate
shortcut to investigate. It cannot establish which strategy a language model uses.

## Estimates and leakage controls

The logistic model and depth-three tree train separately within each category
and axis using five GroupKFold splits by scene. All sibling variants stay together.
Each training scene receives equal total weight. Training features encode the
13 directional rule preferences as −1, 0 or 1 with ties and abstentions mapped
to zero. Each training comparison appears in both candidate orders with opposite
labels. Test preferences compare probabilities in both orders. An uninformative
feature vector ties. These are out-of-fold estimates on authored scenes, with
no guarantee of independence between similar scenes or unseen constructions.

Coverage divides decisive judgments by twice the pair count. Accuracy and
inverse accuracy condition on those judgments. Half credit scores all undecided
judgments at 0.5. Both-direction accuracy uses fully decided pairs. The
`both_all` column includes every pair in the denominator. Official benchmark
scores count ties as wrong. Audit estimates are separate descriptive statistics.

Scene accuracy averages within-scene decisive accuracy among covered scenes.
Percentile intervals resample these scene averages with replacement. These
intervals condition on the predictions and omit uncovered scenes. Single-scene
intervals are blank. Treat sparse, degenerate and exploratory comparisons with
care. No adjustment for searching many slices or refitting across bootstraps
is applied.

Run the regression tests from the repository directory.

```bash
python -m pytest -q data/physical_relations_pilot
```
