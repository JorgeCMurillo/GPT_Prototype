# Reviewing the physical relations pilot

Each active [fit pair](fit/generated/review.md) and [size pair](size/generated/review.md)
has three provisional labels and an `annotation_note` explaining the choice.
The [containment controls](fit/README.md#containment-wording-controls) link matched
jar, lid and cube pairs through `matched_pair_ids`.
The [fit mention-order controls](fit/README.md#mention-order-controls-in-v018)
link five pairs to counterparts that name the successful entity second.
The [size wording controls](size/README.md#matched-wording-controls) also link
each original to its variant and label both forms, including active and passive voice.
The labels describe the task as worded. They cannot tell us which strategy a
model actually used. Human review is pending.

## What does a correct response require?

Assign one primary `reasoning_type` per pair. If an item involves several steps,
choose the one the contrast isolates. These groups have no difficulty ordering.

| Label | Main operation | Example |
| --- | --- | --- |
| `semantic_equivalence` | Restate the premise, including a direct converse | S01d reverses wider and narrower. F28c rephrases “big enough.” |
| `relational_inference` | Bind entities, transfer a result or combine premises | F29a uses hole ordering and the fact that only one washer fits. |
| `physical_relation` | Connect one physical condition to its consequence, in either direction | F04d connects gap width with contact-free passage. |
| `geometric_reasoning` | Use alignment, orientation, shape or multiple spatial constraints | F08f assigns sides to the horizontal and vertical axes. |
| `conservation` | Decide whether an operation preserves a quantity | S08c compares retaining both pieces of paper with discarding one. |
| `property_dissociation` | Separate properties that respond differently to a change | S03b separates pencil length from height above the desk. |

## How strong is the inference?

Read the context and targets without consulting hidden evidence. Use the weaker
of the two directions for `inference_status`. Keep the original answer key.

| Label | Review rule | Fit | Size | Support & coupling |
| --- | --- | ---: | ---: | ---: |
| `entailed` | Both answers follow in the stated idealized setting, including the relevant comparison boundaries. | 50 | 160 | 253 |
| `plausible` | The ordinary reading works with an unstated background assumption such as a centered approach or equal paint coverage. | 94 | 0 | 0 |
| `underdetermined` | A missing decisive comparison, boundary or alternative cause allows a different answer even in the intended scene. | 0 | 0 | 0 |

All 17 previously `underdetermined` fit pairs (`F02d`, `F03c`, `F07c`, `F07d`,
`F08c`, `F09c`, `F10b`, `F10c`, `F11b`, `F11c`, `F12b`, `F12c`, `F16d`, `F21b`,
`F21c`, `F22b`, and `F25c`) were tightened in fit v0.20 (moving 5 to `entailed`
and 12 to `plausible`). See the [fit v0.20 summary](fit/README.md#entailment-and-boundary-wording-revisions-in-v020)
and the earlier [reverse inference audit](fit/reverse_inference_revision_proposals.md).
Size v0.7 states equal paint thickness, inside-bottom tray dimensions and
flat non-overlapping tile layouts explicitly. The corresponding five
previously plausible size pairs now have provisional entailed labels; see the
[wording revision record](size/wording_revision_proposals.md).

## Which cue can mislead?

`cue_design` records one prominent design feature. A cue can mislead in just
one context. Some designs test selective attention without an explicit conflict.

| Label | What to check | Pairs |
| --- | --- | --- |
| `one_axis_blocked` | One axis still clears when the other fails. | F08d/e/g/h, F10d/e/g/h |
| `orientation_override` | Turning the object changes which side faces the constraint. | F07a/b/d/e, F08a/b/f, F09a/b, F10a/b/f, F11a/b, F12a/b/d |
| `crossed_dimensions` | The other comparison points the opposite way in at least one context. | S01a–c |
| `irrelevant_dimension` | Thickness can change without changing the queried surface area. | S07a–j |
| `query_switch` | The action stays fixed and the queried property changes. | S03b, S08b/p, S08s–u |
| `none` | No specific cue design tagged. Other shortcuts may still exist. | Remaining pairs |

## Minimal competing-cue pilot

The [dimension controls](fit/README.md#object-and-opening-dimensions-in-v019)
cross the blocked axis with whether the object or the opening varies.
Width alone misses F08d/g and F10e/h. Height alone misses F08e/h and F10d/g.
The smaller changed number signals success on the four object variants and
failure on the four opening variants. Count these as two scenes. The rotation
pairs F08f and F10f are separate and still favor the smaller horizontal side.

For a direct test of distraction, start with **two pairs per new scene**.
Use one pair where the distracting cue agrees with the answer and one where
it conflicts. Reverse only the distractor between matched contexts. This
covers all four combinations of the relevant and irrelevant comparisons.

The following are unscored drafts. Read the shared first sentence before each
cell. C1 supports T1 and C2 supports T2. All contexts fit the 20-word limit.

### Area

Both rectangular boards have equal length.

| Pair | C1 | C2 |
| --- | --- | --- |
| Aligned | The red board is wider and thicker than the blue board. | The red board is narrower and thinner than the blue board. |
| Conflicting | The red board is wider and thinner than the blue board. | The red board is narrower and thicker than the blue board. |

- T1 — The red board has a larger top area.
- T2 — The red board has a smaller top area.

### Water displacement

Both solid metal spheres are fully submerged in water.

| Pair | C1 | C2 |
| --- | --- | --- |
| Aligned | The red sphere is wider and heavier than the blue sphere. | The red sphere is narrower and lighter than the blue sphere. |
| Conflicting | The red sphere is wider and lighter than the blue sphere. | The red sphere is narrower and heavier than the blue sphere. |

- T1 — The red sphere displaces more water.
- T2 — The red sphere displaces less water.

The spheres may be different metals. Full submersion makes external volume
decisive. Size v0.9 implements this aligned/conflicting water-displacement
comparison as `S12i` and `S12j` (tagged with `cue_alignment`) plus the exact
word-bag swap counterpart `S12k`. Keep these pairs together when reviewing or
splitting data. Within each scene, compare both-direction correctness and the
change in mean margin from aligned to conflicting. Also check whether flipping
just the distractor changes completion choice.

## Reporting and maintenance

The reporter includes all three fields as diagnostic slices under both scoring
methods and copies the note into each scored item. Each slice normalizes the
original weights over its members. Compare matched items within scenes before
interpreting differences between groups with different content. The annotations
have no effect on prompts, labels, weights or the overall metric.

Add new IDs to the appropriate generator's `annotate(...)` groups and regenerate
the suite. Each current ID must occur exactly once. The generator records
counts in its manifest. Earlier frozen pairs remain usable without annotations.
For stored scores, check the full item wording and answer key against the
original evaluation before applying the new metadata. Matching IDs alone
cannot establish that the prompts are unchanged.
