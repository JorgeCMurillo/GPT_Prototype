# Physical relations: fit & clearance

Start with [all 144 active minimal pairs](generated/review.md). These newly authored
cases test rigid/fixed-shape fit and clearance across **five physical principles
(`family`)**, 25 everyday scenarios (`scenario_group_id`), and 3–9 minimal-pair
wording/contrast variants per scenario.

## What the 5 principles test

| Principle (`family`) | What it tests | Scenarios | Pairs | Everyday scenes |
| --- | --- | ---: | ---: | --- |
| `1d_clearance` | **Fixed-orientation 1D passage/clearance:** whether an object clears a boundary or passes through a gap along one constrained axis (overhead, underside, thin floor gap, grate bars, lateral posts/gates). | 6 | 29 | `bridge_truck`, `car_speed_bump`, `door_mat`, `marble_grate`, `stroller_posts`, `car_gate` |
| `orientation_clearance` | **Orientation-dependent passage:** dimensions stay fixed, and rotating the object changes which dimension meets the opening (lengthwise vs. sideways; flat vs. upright; edge-first vs. flat), with numeric width-and-height controls. | 6 | 38 | `pole_doorway`, `bookshelf_doorway`, `coin_slot`, `tabletop_hallway`, `book_shelf`, `bottle_fridge_shelf` |
| `fitting_around` | **Inverse clearance (outer around inner):** an outer moving object must be larger than the inner object or opening it slides over or covers. | 5 | 29 | `ring_finger`, `sleeve_pipes`, `lid_pot`, `cap_bottle`, `washer_bolt` |
| `containment_capacity` | **Containment capacity:** remaining room, rigid contents below a box rim, and usable remaining cube-shaped space. | 3 | 19 | `jar_marbles`, `box_block_stack`, `box_cube_space` |
| `path_obstruction` | **Occupied space & bounded-path blocking:** whether an obstacle sitting inside a door's, driveway's, path's, or track's path stops movement. | 5 | 29 | `door_open_box`, `door_shut_block`, `driveway_van`, `bike_path_log`, `train_track_block` |
| **Total** | | **25** | **144** | |

## Hallway wording in v0.23

F10c states that the tabletop fits on edge and is too wide when flat. Catching on both sides at the entrance replaces scraping the walls during passage. The reverse inference assumes a straight approach in one of those two orientations. Only F10c needs fresh model scores relative to [v0.22](archive/v0_22_lid/review.md).

## Lid wording in v0.22

F16c now contrasts a lid resting on the rim with one slipping inside the pot. The smaller lid needs no inner ledge. Only the two targets changed from [v0.21](archive/v0_21_passage/review.md). Use fresh model scores for F16c.

## Passage wording in v0.21

F26b and F26e now ask whether the train can roll the full length of the track. A fixed block across the middle still allows the train to travel partway. F05d and F05e describe a stroller that does not fit or is blocked at the posts. Neither outcome requires the stroller to become wedged.

The [v0.20 release](archive/v0_20_entailment/review.md) preserves the original wording. All other prompts, all answer keys and all weights are unchanged. Use new likelihoods for the four revised pairs.

## Entailment and boundary wording revisions in v0.20

Version `0.20-rigid-fit-entailment-wording-pilot` resolves all **17 previously
`underdetermined` pairs** while preserving all 127 other [v0.19 prompts and
answer keys](archive/v0_19_opening_controls/pairs.jsonl), family/scenario
weights, and matched diagnostic controls unchanged:

- **Equality boundaries in reverse dimension pairs (`F02d`, `F03c`, `F16d`):** Replaced strict negative targets with boundary-inclusive `no higher than` / `no thinner than` / `no wider than` (matching `F04c`/`F06d`), added wheel-straddling chassis stability to `F02d`, and centered horizontal placement to `F16d`. (`F02d` and `F16d` move from `TargetDiff: variable swap` to `concept swap`, leaving 12 target variable swaps across all 5 families.)
- **Explicit bounds in forward orientation negations (`F07d`, `F10b`, `F11b`, `F12b`):** Replaced vague adjectives (*long/narrow*, *tall/low*) with explicit blocking and clearing dimension comparisons while retaining `ContextDiff: negation` and original targets.
- **Binary orientation restrictions in reverse orientation pairs (`F07c`, `F08c`, `F09c`, `F10c`, `F11c`, `F12c`):** Added explicit two-way orientation constraints (*lengthwise or sideways*, *flat or upright*, *edge-first or face-first*, *flat or on edge*, *sideways or upright*) to rule out intermediate tilt angles without changing targets.
- **Standalone capacity & geometry fixes (`F21b`, `F21c`, `F22b`, `F25c`):** Specified marble-deep space in `F21b`, single-marble addition (`one more marble`) in `F21c`, radial distance from the hinge along the door's swing line in `F22b`, and partial-opening vs. full-width-blocking targets in `F25c`.

Fit now has **0 `underdetermined`**, **50 `entailed`**, and **94 `plausible`** pairs. Recompute likelihoods for the 17 edited pairs rather than reusing v0.19 scores.

## Object and opening dimensions in v0.19

Each new pair holds the object fixed and changes one measurement of the opening.
The original pair changes the same measurement of the object. Both use identical
targets and clearance margins. The two contexts in each pair differ by one number.

| Scene | Axis | Vary object | Vary opening | Values compared (cm) | Fixed comparison (cm) |
| --- | --- | --- | --- | ---: | ---: |
| Bookshelf through doorway | Height | F08d | F08g | 190 and 210 | 200 |
| Bookshelf through doorway | Width | F08e | F08h | 80 and 100 | 90 |
| Tabletop through hallway | Width | F10d | F10g | 100 and 140 | 120 |
| Tabletop through hallway | Height | F10e | F10h | 220 and 260 | 240 |

In F08d a 190 cm bookshelf clears a 200 cm doorway. In F08g a 200 cm bookshelf
needs the 210 cm doorway. Both reports group the eight items by
`varying_dimension_owner` and link each match via `matched_pair_ids`.
Choosing the smaller changed numeral as the successful case scores 50% on
these eight items. The separate rotation controls F08f and F10f keep all
dimensions fixed and are outside this comparison.

All 140 [v0.18 prompts and answer keys](archive/v0_18_mention_order/pairs.jsonl)
are preserved. Both scenes retain 1/30 of the fit score each. Their eight
variants now share that weight equally. Scoring v0.19 requires all 144 pairs.

## Crossed mention order

The [optional diagnostic](mention_order/review.md) includes two scenes per fit
family. Its ten scenes each have four versions. The entity that succeeds
appears first or second in the context, independently of whether its outcome
appears first or second in the target. Swapping entity names within each
pair reverses the correct answer. Clause reordering preserves the words and
physical assignments across versions.

Eight rows reproduce the original truck, pole, book and train controls.
The washer contrast remains in the original release because it also changes
the comparative adjective. Six other scenes add coverage of cars, rings,
pipes, jars, boxes and doors. The 40 diagnostic pairs carry equal weights
and are excluded from the 538-pair core and its aggregate score.

Compare the two context orders at each fixed target order. If the direction
of the gap reverses when the targets reverse, also inspect the matched versus
reversed order scores. This comparison helps separate a preference for the
first-mentioned item from a preference for matching the order of names.
Treat the ten scenes as repeated measurements across conditions.

Regenerate with `python3 -m data.physical_relations_pilot.fit.mention_order`
from the repository root. Use `--category fit_mention_order` with
`scripts/evaluate_physical_relations.py` to score this diagnostic.

## Mention order controls in v0.18

The five new pairs name the successful entity second. Each keeps the targets,
physical assignments and gold judgments of its [v0.17 match](archive/v0_17_linguistic_controls/review.md).
Within each new pair, swapping the two names in the context reverses the answer.

| Scene | Successful entity first | Successful entity second | Change between versions |
| --- | --- | --- | --- |
| Trucks | F01f | F01h | Describe the higher truck first. |
| Poles | F07g | F07i | Describe the crosswise pole first. |
| Books | F11e | F11f | Describe the upright book first. |
| Washers | F29d | F29e | Reverse the subjects and change “wider” to “narrower.” |
| Trains | F26f | F26i | Describe the blocked track first. |

Both reports group these ten items by `successful_entity_position` and record
`matched_pair_ids`. For a strict word-order comparison, use the four matches
that preserve every word. Review the washer comparison separately because
it also changes the adjective. Matching the first entity in the context to
the first in the target scores 50% across the ten items under either metric.

All 135 previous prompts and answer keys are preserved. Family and scenario
weights stay fixed. Each new pair shares the weight of its scene with the
existing variants. Scoring v0.18 requires all 140 pairs.

## Linguistic diversity controls in v0.17

Version `0.17-rigid-fit-linguistic-controls-pilot` adds **18 minimal pairs** across
existing scenarios while preserving all 117 [archived v0.16 prompts and gold
judgments](archive/v0_16_containment_controls/review.md). Family and scenario
weights are unchanged; new variants share their existing scenario weight.

- **Target entity swaps (`TargetDiff: variable swap`, 5 pairs):** `F01f` (`bridge_truck`), `F07g` (`pole_doorway`), `F11e` (`book_shelf`), `F29d` (`washer_bolt`), and `F26f` (`train_track_block`) — exact word-bag swaps in both contexts and targets, raising target variable swaps from 4 to 9 across all 5 families.
- **Matched `context_voice` (active ↔ passive, 3 matched pairs):** `F22e` ↔ `F22f` (`door_open_box`), `F24e` ↔ `F24f` (`driveway_van`), and `F27d` ↔ `F27h` (`box_block_stack`), holding targets and gold evidence fixed.
- **Matched `target_voice` (active ↔ passive targets, 3 matched pairs):** `F16a` ↔ `F16f` and `F16b` ↔ `F16g` (`lid_pot`), plus `F26g` ↔ `F26h` (`train_track_block`), holding contexts and gold evidence fixed.
- **Matched non-`can`/`cannot` target forms (`fit_target_form`, 4 matched pairs):** `F01a` ↔ `F01g` (`clears cleanly`/`hits`), `F05a` ↔ `F05e` (`rolls freely`/`is blocked`), `F07f` ↔ `F07h` (`passes straight through`/`jams across`), and `F17a` ↔ `F17e` (`slips loosely`/`too tight`).

## Containment wording controls

Version `0.16-rigid-fit-pilot` adds five pairs in the three existing scenes.
The 18 containment pairs comprise six jar pairs, seven block-stack pairs
and five cube pairs. Each scene retains 1/15 of the fit score. Variants
share that weight equally.

| Comparison | Diagnostic field | Held fixed | Change |
| --- | --- | --- | --- |
| F21e ↔ F21f | `jar_target_polarity` | Both jar contexts | Ask which jar has room or which has no room. |
| F27b ↔ F27f | `rim_comparative` | Lid targets | Reverse argument order and replace higher with lower. |
| F27b ↔ F27g | `lid_target_form` | Both rim comparisons | Predict contact with rim or blocks instead of can/cannot close. |
| F28b ↔ F28e | `cube_comparative` | Cube targets | Reverse argument order and replace larger with smaller. |

Both scoring methods report these comparisons. Each condition contains only
one pair. The `matched_pair_ids` list records both matches for F27b without
counting that item twice in the score. The jar contexts have identical word
bags, while the targets differ by one color word. These jar judgments assume
comparable marbles and enough space for another in the half-full jar.
The jar target polarity change also changes the sentence structure.

All 112 earlier prompts and gold judgments are preserved. Scoring v0.16
requires all 117 pairs. The linked v0.14 and v0.15 reports cover
the earlier inventory only.

## Scope archive and wording proposals

The 15 original strap, mud/boots, hamper/clothes, and stream/stone pairs are
preserved in [the v0.2 archive](archive/nonrigid_v0_2/README.md), including source
definitions, gold evidence, and provenance. They are excluded from active
generation and scoring. Their IDs remain reserved; remaining IDs are unchanged.
The active version is `0.16-rigid-fit-pilot`; scores from v0.2 are not directly
comparable because the item inventory and hierarchical weights have changed.

Containment now has three scenarios with 5–7 variants each. Under equal-family
weighting it receives 20% of the fit score, divided equally among the scenarios.
The jar contributes one third of containment (one fifteenth of the fit score).
The remaining examples retain pending human wording review; the archive change
does not certify the remaining contexts as fully specified rigid-body situations.

[Assumption wording notes](assumption_wording_proposals.md) record the accepted
F09a coin/slot and F22a door/box revisions, now applied to active items. Other
variants and scenario proposals retain pending wording review. The v0.4 wording
change also means that v0.3 scores should be identified by their dataset hash.

Version v0.5 clarifies inner dimensions in F13a/b/d (ring opening), F14a
(sleeve opening), and F17a/b (cap opening), retaining the original contrast
structure. This resolves which dimension is compared; reverse-inference
assumptions remain under review. Identify results by their dataset hash.

Version v0.6 applies the accepted F08c bookshelf reverse contrast. The current
contexts share “The bookshelf is taller than the doorway, but shorter flat”
and differ only in clears/hits; targets are lying flat/standing upright.
The context does not enumerate the target alternatives.

Version v0.7 updates 14 pairs with the same short-context approach:

- F04c: can/cannot fall through without touching the bars; wider/no wider targets include equality.
- F13d/F17d: loose enough/too tight to slide makes the fit diagnosis explicit; compare openings with wider/no wider.
- F14c/F14d: outside diameter replaces ambiguous pipe thickness or width.
- F09b/F09c: slot height and width bounds match the forward variant; passage is considered in the current orientation.
- F22c/F23c/F24a–c/F25b/F26b: shared otherwise-clear settings make absence of the named obstruction informative.

All 74 IDs and the accepted car, bookshelf, and door/box minimal pairs are
preserved. Length caps remain 20 context words and 12 target words. Changes to
F04c/F13d/F17d make their targets concept contrasts; two exact target entity-swap
pairs remain. Human wording review is still pending.

Version v0.8 adds eight containment pairs with fresh IDs:

- F27a–d (`box_block_stack`): block-stack height relative to the rim, with a flat lid that must close without moving the blocks (including `F27d` reverse inference).
- F28a–d (`box_cube_space`): whether remaining open/cube-shaped space can fully contain a wooden cube (including `F28d` cube-first reversed-polarity comparison across every direction).

Each scenario has an adjective flip, an exact entity-order swap, and a negation
variant, plus a fourth contrast (`F27d` reverse diagnostic; `F28d` cube-first
polarity flip). The primary pairs use the accepted wording. Boundary contact is allowed
for a flat lid resting on flush contents and for a cube fitting entirely into an
equal-sized cubic space; the negation variants include those equality cases in
their structured evidence. Entrance passage and rearrangement are not inferred
from the cube's containment target. These cases retain pending human review.

Version v0.9 applies the accepted F25c and F26c reverse-inference revisions.
F25c uses can/cannot ride past a log that is too high to ride over, while staying
on the narrow path; its beside/across targets are retained. F26c uses can/cannot
roll past a fixed block without contact, with clear-of/in-the-train's-path
targets. Both are context negation contrasts. F21c retains its authored jar
fullness contrast. The inventory at v0.9 is 82 pairs across 24 scenarios.

Version v0.10 adds two matched sleeve/pipe variants while retaining F14a:

- F14e names the copper pipe first and flips narrower/wider, preserving F14a's can/cannot-slide targets.
- F14f preserves F14a's exact contexts and uses slides freely/too tight targets instead.

The sleeve/pipe scenario now has six variants. They share its existing scenario
weight; adding wording variants does not increase the scenario's total weight.
The v0.10 inventory was 84 pairs across the same 24 scenarios. Qwen3 results
are saved separately for the frozen 82-pair v0.9 and 84-pair v0.10 inputs. The
matched wording comparison (local file `runs/research/physical_relations/qwen3_778m_finewebedu_20b_fit_v010_20261212/wording_comparison.md`)
records the F14a/F14e/F14f results under both scoring methods.

Version v0.11 adds 10 minimal contrasting synonym pairs (2 per family) inside
existing scenarios to test lexical diversity and robustness without changing
family or scenario weights:

- `1d_clearance`: `F01e` (`above`/`below`, `fits under`/`too tall for`), `F05d` (`slimmer`/`broader`, `fits`/`does not fit`).
- `orientation_clearance`: `F07e` (`end-first`/`crosswise`, `fits straight through`/`jams across`), `F12d` (`horizontally`/`vertically`, `clears`/`hits`).
- `fitting_around`: `F13e` (`larger`/`smaller across`, `fits loosely`/`too tight`), `F16e` (`larger`/`smaller diameter`, `spans the top`/`slips inside`).
- `containment_capacity`: `F21d` (`only partly filled`/`filled to the brim`, `still has room`/`has no room`), `F27e` (`stays under`/`extends past`, `shuts cleanly over`/`hits the top block`).
- `path_obstruction`: `F22d` (`out of`/`in the way of`, `swings fully open`/`stops against`), `F25d` (`sits off`/`spans`, `rides smoothly past`/`has to stop at`).

The v0.11 inventory was 94 pairs across 24 scenarios (3–6 variants per
scenario). Existing v0.9/v0.10 Qwen3 results remain attached to their frozen
inputs. The v0.11 synonym variants are evaluated in a separate
94-pair synonym comparison (local file `runs/research/physical_relations/qwen3_778m_finewebedu_20b_fit_v011_20261212/synonym_comparison.md`).

Version v0.12 adds 8 low-shortcut pairs targeting word-level correlations in
`fitting_around` and `path_obstruction`:

- `F13f` (`ring_finger`): exact same-word-bag `narrower` entity swap.
- `F29a–c` (`washer_bolt`, new `fitting_around` scenario): outer-varies and inner-varies `only one slips over` exact word-bag eliminations plus bolt-first `smaller`/`larger across`.
- `F24d` (`driveway_van`) and `F26d` (`train_track_block`): exact same-word-bag 1D `between` ordering swaps with no blocking/clearing cues.
- `F25e` (`bike_path_log`) and `F26e` (`train_track_block`): neutral `left`/`right` lane matching and `track A`/`track B` identity matching.

The v0.12 inventory was 102 pairs across 25 scenarios (3–6 variants per
scenario). Those additions are evaluated in a separate
102-pair comparison (local file `runs/research/physical_relations/qwen3_778m_finewebedu_20b_fit_v012_20261212/addition_comparison.md`),
with the earlier input snapshots and results preserved.

Version v0.13 adds four exact same-word-bag context variable swaps:

- F03d (`door_mat`): door clearance versus mat thickness, retaining greater in both contexts.
- F04d (`marble_grate`): grate gap versus marble, retaining wider in both contexts and asking about contact-free passage.
- F07f (`pole_doorway`): swaps which of poles A/B points end-first versus crosswise, with targets fixed on pole A.
- F11d (`book_shelf`): swaps which of books A/B lies flat versus stands upright, with targets fixed on book A.

The two orientation pairs give shared fit constraints and retain both orientation
terms in both contexts, testing assignment of orientations to objects. Targets
hold the queried object's current orientation fixed. The clearance swaps keep
one comparative unchanged while reversing its arguments.

All six clearance scenarios and two of the six orientation scenarios now have
context variable swaps. Family and scenario weights are unchanged; variants
share their scenario weight. The v0.13 inventory was 106 pairs across the same
25 scenarios. The four v0.13 additions are evaluated in the
106-pair variable-swap comparison (local file `runs/research/physical_relations/qwen3_778m_finewebedu_20b_fit_v013_20261212/variable_swap_comparison.md`);
earlier results retain their frozen inputs. Human wording review remains pending.

Version v0.14 adds six numeric two-axis contrasts inside existing orientation
scenarios:

- `F08d/e` (`bookshelf_doorway`): width clears while height fails, and height clears while width fails.
- `F10d/e` (`tabletop_hallway`): the same complementary controls in a second setting.
- `F08f/F10f`: object and opening dimensions stay fixed; changing which side is horizontal reverses passage feasibility.

All six specify rectangular geometry and a rigid object presented face-on.
Targets require straight passage without turning and without contact, ruling out
rotation or tilting to rescue a blocked dimension. Structured gold computes both
axis comparisons from dimensions in centimeters and the assigned horizontal
side; equality does not count as contact-free clearance. The rotation pairs use
`ContextDiff: number` because the changed numeral identifies the horizontal
side, while `context_manipulation: orientation_flip` records the physical change.
The other four use `context_manipulation: dimension_change`.

The v0.14 inventory was 112 pairs across the same 25 scenarios and five
families. Both expanded scenarios now have six variants; each retains its
existing 1/30 share of the overall score. The v0.14 evaluation (local file `runs/research/physical_relations/qwen3_778m_finewebedu_20b_fit_v014_20261212/report.md`) includes all six additions.

Version v0.15 adds [diagnostic annotations](../ANNOTATIONS.md) to all 112 pairs.
Prompts, gold judgments and weights are unchanged from v0.14. The metadata
changes the dataset hash. The annotated Qwen3 reports (local file `runs/research/physical_relations/qwen3_778m_finewebedu_20b_fit_v015_annotations_20261212/README.md`)
reuse the frozen v0.14 likelihoods. Earlier runs retain their original inputs and results.
Human wording review remains pending.

## Design constraints

- **Rigid/fixed-shape scope:** Material-dependent deformability is excluded for now.
- **Length caps:** Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`).
- **Contrast coverage:** Includes `antonym` flips (with reversed entity orders), exact same-word-bag `variable swap` contexts, absence/presence `negation`, `reverse_diagnostic` inference (including a `TargetDiff: variable swap` pair), a two-pipe `comparative_chain`, numeric two-axis `dimension_change` controls, and fixed-dimension orientation changes.

## Regeneration & scoring

Regenerate from the repository root:

```bash
python3 data/physical_relations_pilot/fit/generate.py
```

Evaluate a downloaded causal model on the current pairs:

```bash
python3 scripts/evaluate_physical_relations.py \
  --model /path/to/local/checkpoint \
  --out-dir runs/research/physical_relations/my_model_fit \
  --device cuda:0 --batch-size 8
```

The evaluator freezes the benchmark inputs, records checkpoint provenance,
saves all four conditional likelihoods and the underlying token scores, and
produces both context-sensitivity and completion-choice reports. It uses float32
with eager attention, mean full-target likelihoods, and the existing evaluator's
BOS convention. Saved reductions and aggregate scores are reconstructed, and
batched likelihoods are checked against direct single-sequence calculations.

Score a model's four conditional target log-likelihoods (`S11`, `S12`, `S21`, `S22`) with the shared hierarchical reporter:

```bash
python3 data/physical_relations_pilot/report.py \
  --category fit \
  --scores path/to/scores.jsonl \
  --output-dir path/to/report_out
```
