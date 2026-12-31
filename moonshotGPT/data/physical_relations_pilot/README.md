# Custom physical relations

The default evaluation includes [counterbalanced mention orders](order_controls.csv) via the [shared loader](../../evaluation/mention_order/) and contains **609 pairs**. The source release and its review records are documented below.

## Theoretical foundations

The Size and Support and Coupling drafts draw on developmental research. The examples below translate physical questions into written contrasts. [Fit](fit/) uses geometric constraints such as clearance.

| Research background | What to look for in the items |
| --- | --- |
| [Piaget, *The Child's Conception of Number* (1952), chapter 1](https://books.google.com/books/about/The_child_s_conception_of_number.html?id=gEJsvgAACAAJ) | **Conservation of liquid quantity.** Maya pours all the milk into a narrower straight-sided jar without spilling. Ask about volume and the answer is “unchanged.” Ask about depth and the answer is “greater.” [S11c](size/volume_v0_1_draft.md) |
| [Hespos and Baillargeon (2008), physical support](https://pubmed.ncbi.nlm.nih.gov/17825814/) | **Support and contact.** Eva releases a block on top of a post or against its smooth side. The block touches the post in both versions. Only the top supports it after release. [G03a](support_and_coupling/gravity_support_v0_1_draft.md) |
| [Hespos and Baillargeon (2001), containment](https://pubmed.ncbi.nlm.nih.gov/11340923/) | **Containment and transport.** Ana lifts a cup or a bottomless tube surrounding a marble. The cup carries the marble up. The tube leaves it on the table. The paper studied how much of an object a container hides. The lifting example is the benchmark's own application. [C02a](support_and_coupling/containment_transport_v0_1_draft.md) |

## Active review

The [review queue](generated/review_queue.md) groups flags by scene and includes both reviewers’ reasons, suggested edits and the original keyed outcomes. Record decisions in `human_grade` and `human_note` in the [label sheet](review_labels.csv). To refresh the queue from the active releases, run `python -m data.physical_relations_pilot.review_queue` from the repository root.

Three agents reviewed the original 557 pairs across Fit, Size and Support and Coupling. Each scene went to one first reviewer. They saw anonymized contexts with shuffled targets and graded the weaker direction. A different agent independently reviewed every C, D or disagreement with the answer key. The 40 optional Fit order controls and the original 12 draft pairs are outside this review.

The [cider comparison](size/README.md#cider-comparison-in-v010) in S12l and S12m received two fresh A ratings per pair. The [train and stroller comparisons](fit/README.md#passage-wording-in-v021) in F26b/e and F05d/e also received two fresh reviews each. The [brick and poster comparisons](support_and_coupling/README.md#wording-in-v03) in G06f and A01b/g were clarified and independently reassessed. The [review history](review_history.csv) preserves the previous assessments. F25c and F02a–c were accepted as written under everyday assumptions.

Two reviewers independently checked the revised [lid](fit/README.md#lid-wording-in-v022), [brick and tabletop](support_and_coupling/README.md#brick-and-tabletop-wording-in-v04) pairs. Both agreed with the keys on all eight. Both graded all four tabletop variants A.

The [hallway](fit/README.md#hallway-wording-in-v023) and [tile and tray](support_and_coupling/README.md#tile-and-tray-wording-in-v05) revisions received two independent reviews each. Both reviewers agreed with the key on all nine pairs and graded all three tile variants A.

The grades are advisory and leave the authored inference labels, answer keys and scoring weights unchanged. A change to either context or target invalidates the previous review. A human grade closes a flag for that exact wording.

See the [four proposed conservation crossings](conservation_crossings.md) for a separate Size pilot.

The [growing and shrinking extension](size/growth_cue_review.md) includes [21 pairs](size/growth_cue_pilot.md) in Size for **578 active pairs** overall. These additions received an editorial key check with the answers visible. Independent human review is pending.

See the [annotation guide and minimal competing-cue pilot](ANNOTATIONS.md)
for the reasoning, inference and cue labels attached to the active suites.

The original [12 draft pairs](generated/review.md) remain available below.
The newer [fit and clearance suite](fit/README.md) contains 144 active pairs;
[15 flexible-material and fluid examples](fit/archive/nonrigid_v0_2/README.md)
are archived for reuse outside its rigid-body scope.
The [qualitative size pilot](size/README.md) contains 181 pairs covering length,
area, and volume, balanced across twelve skills, 54 sub-scenarios, and 78 authored scenes.

## Diversity and artifact audit

The [audit](benchmark_audit/README.md) covers all three active categories,
including [support and coupling](support_and_coupling/README.md) with its
253 pairs across 97 scenes. The [first report](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_relations/benchmark_audit_v1/report.md)
covers 538 pairs across 189 scenes. See the [initial findings](https://github.com/JorgeCMurillo/GPT_Prototype/blob/0eac40bc58ee086b3ec3e8ba86becf6fd2ba6176/moonshotGPT/data/audit_reports/physical_relations/benchmark_audit_v1/findings.md) for the volume controls to review first.

## Support and coupling controls

The [target clause controls](support_and_coupling/README.md#target-clause-order) reverse two simultaneous outcomes in 19 pairs. The separate [comparison pilot](../../diagnostics/target_converse_pilot/generated/review.md) tests equivalent single-clause comparisons across size, space, time and quantity.

The following comparisons cross mention order with whether a competing cue
agrees with the answer. The draft records below correspond to active pairs. Each row uses the same
targets across all four pairs. Read the columns in pairs to isolate the
effect of mention order, then compare aligned and conflicting cues at fixed order.

| Scene and competing cue | Aligned, relevant entity first | Aligned, relevant entity second | Conflicting, relevant entity first | Conflicting, relevant entity second |
| --- | --- | --- | --- | --- |
| [Linked wagon and proximity](support_and_coupling/attachment_and_contact_v0_1_draft.md) | A12a | A12d | A12b | A12e |
| [Supporting box and weight](support_and_coupling/gravity_support_v0_1_draft.md) | G08a | G08d | G08b | G08e |
| [Heavier seesaw cube and size](support_and_coupling/stability_and_balance_v0_1_draft.md) | B07a | B07g | B07b | B07e |

Keep the additional target variants A12c, G08c and B07f separate when
comparing these four conditions. Count each row as one scene.

## Original draft

Start with [all 12 draft pairs](generated/review.md). These newly authored cases
start with size, weight, and fit. Those are provisional browsing labels: the
knowledge partition and scoring groups are intentionally undecided. The official
EWoK physical-relations items were not consulted.

The aim is to review concrete situations before expanding or categorizing them.
There are 12 authored pairs and 24 distinct context texts, with no automatic
name rotations or wording expansions. P09 and P12 share a sphere-clearance rule;
P10 and P11 share a rectangular-clearance rule. Pair counts are not counts of
independent physical principles.

The draft includes direct measurements, a two-premise comparison, equality,
crossed length/width and volume/weight, equal density, a balance scale, aperture
clearance, two-dimensional fit, and fixed orientation. Geometry cases exclude
deformation; rectangular cases constrain orientation and passage. Review notes
identify assumptions and missing contrasts. Some contexts are longer than the
quantitative pilot's 20-word limit; no such limit is imposed here.

`generated/pairs.jsonl` uses the same four context/target combinations as the
quantitative suite: Context1 supports Target1 and Context2 supports Target2.
Gold evidence and the rule used to check the intended contrast accompany each
context. No official dataset extension, exhaustive coverage, final score,
evaluation split, or model results are claimed.

Regenerate from the repository directory:

```bash
python3 data/physical_relations_pilot/generate.py
```

The generator checks opposite structured judgments, unique IDs and pairs, and
exclusion of ambiguous equality boundaries in fit cases. These checks establish
consistency of the modeled evidence; they do not prove natural-language
entailment. Human review of wording and physical assumptions remains pending.
Regeneration replaces only the three known files in `generated/`.

For eventual evaluation, retain all four conditional target likelihoods per
pair. Context sensitivity can then compare each fixed target across the two
contexts, as in the quantitative benchmark. The original draft has no reporter or inference integration. Future aggregation should follow the reviewed item designs;
these provisional labels do not define equally weighted knowledge categories.
