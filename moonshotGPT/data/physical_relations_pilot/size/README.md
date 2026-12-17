# Physical relations: qualitative length, area, and volume

Start with [all 181 implemented minimal pairs](generated/review.md). This pilot
tests **1D linear extent, 2D surface area, and 3D volume/capacity** from physical
observables and geometric relations, without digits, unit conversions, or numeric
arithmetic. Human wording review is pending; no size model results are claimed.

## One-step size changes in v0.12

[Read the 16 new pairs and their constraints](growth_cue_pilot.md#one-step-size-changes). Each of the two new sub-scenarios has four scenes and one matched control per scene.

| Sub-scenario | IDs | What the control changes |
|---|---|---|
| `temporal_size_comparison` | S03k–r | Which observation comes first in the description |
| `addition_and_removal` | S03s–z | The words used for adding and removing material |

The [archived v0.11 release](archive/v0_11_size_change/pairs.jsonl) preserves the previous 165 pairs. Their text and keys are unchanged. The seven sub-scenarios within `length_invariance` now each carry 1/84 of Size. Each new scene carries 1/336, split evenly between its two wordings. Other skills keep their previous weights. Compare scores using a common version.

## Growing and shrinking in v0.11

The [five pairs S03f–j](growth_cue_pilot.md) test changes relative to a fixed reference. The [cue inventory](growth_cue_review.md) distinguishes active items from proposals. Run `python3 data/physical_relations_pilot/size/generate.py` after editing the cases in `size/generate.py`, then refresh the Physical Relations review queue.

In v0.11 this sub-scenario received 1/60 of Size. The jar, sweater and skirt each receive one third of that share. S03f–g switch time order, S03h–i reverse the direction of inference, and S03j swaps the two landmarks. The sweater items assume unchanged stretch and layers and are labeled `plausible`. The other three are `entailed` under their fixed references.

The [archived v0.10 items](archive/v0_10_cider/pairs.jsonl) preserve the previous scoring input. All previous prompts and keys are unchanged. Only the weight distribution within `length_invariance` changes. Use the same release for comparisons.

## Cider comparison in v0.10

S12l and S12m now name the person filling the glass and pitcher. Both targets compare how much cider each vessel now contains. The glass is full in both contexts, while the pitcher is only partly full. The second context changes the amount poured into the pitcher from one cup to two. The picture is for review only. The evaluation still uses text alone.

![A full glass with one cup and a partly filled pitcher with one or two cups](cider.svg)

The [previous release](archive/v0_9_volume/review.md) preserves the original wording. All other pairs, evidence, keys and weights are unchanged. Use fresh likelihoods for the two revised pairs.

## Volume family and sub-scenario hierarchy in v0.9

Version `0.9-size-volume-pilot` adds **69 volume minimal pairs** (`S09a`–`S12r`)
across **4 skills**, **15 balanced sub-scenarios (`subscenario_id`)**, and **31
everyday scenes (`scenario_group_id`)**, while preserving all 91 [archived v0.8
length and area items](archive/v0_8_area_controls/review.md) with identical
wording, gold evidence, and contrast designs.

The scoring hierarchy adds an explicit **`subscenario_id`** level between
`skill_id` and `scenario_group_id`:
**family → skill → sub-scenario → everyday scene → contrast design → paired variant**.
Existing `1d_extent` and `area` scenes map 1-to-1 to their own `subscenario_id`,
preserving their relative weights. Inside `volume`, each sub-scenario receives
equal weight within its skill regardless of how many everyday scenes or matched
linguistic controls it contains:

- `dimension_volume` (`S09a–r`, 18 pairs): `prism_dimensions`, `cylinder_dimensions`, `similar_3d_shapes` (1/3 each).
- `capacity_and_transfer` (`S10a–p`, 16 pairs): `pour_transfer`, `depth_compensation`, `unit_filling` (1/3 each).
- `volume_conservation` (`S11a–q`, 17 pairs): `liquid_pour_conservation`, `clay_reshaping`, `butter_block_slicing`, `cube_restacking` (1/4 each).
- `volume_dissociation` (`S12a–r`, 18 pairs): `wall_thickness_capacity`, `volume_vs_surface_area`, `container_height_vs_liquid`, `weight_vs_displacement`, `fullness_vs_liquid_volume` (1/5 each).

Matched volume controls add diagnostic slices for `height_comparative` (`S09a/f`),
`pour_target_form` (`S10c/d`), `ladle_count_basis` (`S10k/m`), `wall_comparative`
(`S12a/c`), `cue_alignment` (`S12i/j`, `S12p/q`), and `synonym_predicate` (`S09h/q`,
`S10g/o`, `S11l/o`, `S12a/o`), and extend `clause_order`, `context_voice`,
`target_voice` (`S09m/p`, `S12j/n`), and `action_order` (`S11e/f`, `S11k/p`). All
160 pairs in v0.9 carry provisional `entailed` labels. Compare aggregate scores
using the release hash because `1d_extent`, `area`, and `volume` now share `size`
equally (1/3 each; 1/12 per skill).

## Area controls in v0.8

The current suite includes **63 area pairs** and 28 length pairs across
36 scenes. It retains the [85 v0.7 items](archive/v0_7_area_wording/review.md)
with their original wording and gold evidence, including all seven clarifications.

| Pair | Comparison |
| --- | --- |
| S07j | Reverse the sanding order in S07g. The second tile mentioned keeps its top area. |
| S08q | Reverse the action order in S08h. Discarding now precedes keeping. |
| S08r | Make a longer row by rearranging existing tiles or adding tiles. Only adding tiles increases coverage. |
| S08s | Rearrange a square into a row. Its length increases while coverage stays constant. |
| S08t | Stack adjacent sheets. The covered desk area shrinks while paper area stays constant. |
| S08u | Spread stacked sheets side by side. The covered desk area grows while paper area stays constant. |

The `action_order` report compares S07g/S08h (`preserving_first`) with
S07j/S08q (`reducing_first`). Each comparison holds the targets and word
inventory fixed. The new paper overlap scene receives one quarter of the
area conservation skill. Compare aggregate scores using the same release
because scene and variant weights within skills have changed.

## Applied area wording revisions

Version `0.7-size-area-wording-pilot` applies the reviewed revisions to seven
pairs: S06e/h, S07d, S08a/b and S08o/p. Paint contexts specify equal paint
thickness; tray contexts and targets refer to rectangular inside bottoms;
tile contexts explicitly preserve flat, non-overlapping layouts. The
area-versus-length items specify matching square tiles and use "rearranges,"
with "by Maya" immediately after the passive verb.

The v0.7 suite retained 85 pairs, all gold evidence and answer keys, and identical
item weights. Only S07d changes target wording. Previously plausible size
items now state the missing conditions and carry provisional entailed labels;
human wording review remains pending. See the [implemented wording record](wording_revision_proposals.md)
and [archived v0.6 inputs](archive/v0_6_target_voice/README.md). Recompute
likelihoods for changed prompts rather than reusing earlier scores.

## Target swaps and voice variation

Version `0.6-size-target-voice-pilot` adds the nine requested target entity-swap
pairs and thirteen voice-related pairs to v0.5. All 63 previous contexts,
targets and gold evidence are preserved. That release had **85 pairs**,
including **57 area pairs**, across the same eight skills and 35 scenes.

| Added target swaps | Context source | Contrast |
| --- | --- | --- |
| S05i, S05j | S05a, S05f | Smaller-area towel switches identity, under active and passive contexts. |
| S05k, S05l | S05c, S05h | Which square napkin can cover the other, under both context contrast designs. |
| S06m | S06b | Which tabletop has greater top area. |
| S06n | S06d | Which mat is narrower, inferred from area. |
| S06o | S06f | Which garden bed has more planting space. |
| S08i, S08j | S08d, S08f | Which patio is smaller, using laid tiles or remaining stock. |

The nine additions raise area target swaps from four to thirteen. Three
additional voice renderings reuse entity-swap targets, giving **16 area target
variable-swap pairs** and **19 across size**. These are paired-row counts;
linguistic renderings are not independent physical cases. There are 48 context
variable-swap pairs across size.

| Voice comparison | Active IDs | Passive IDs | Fixed text |
| --- | --- | --- | --- |
| Towel contexts with entity-swap targets | S05i | S05j | Targets |
| Sanding contexts | S07c, S07g | S07h, S07i | Targets |
| Paper-cutting contexts | S08k, S08m | S08l, S08n | Targets |
| Tile rearrangement contexts | S08a, S08b | S08o, S08p | Targets |
| Coaster-covering contexts | S05d | S05m | Targets |
| Napkin target voice | S05n, S05p | S05o, S05q | Contexts |

Four of the thirteen voice additions are compact active baselines: S08k/m
retain the paper-cutting operations, and S05n/p omit the target's redundant
"Laid flat" phrase because both contexts already specify flat squares. These
allow matched passive versions within the word caps. All matched voice
renderings preserve the source gold evidence. In v0.6 the tile-query passive
S08p inherited S08b's pending non-overlap assumption; v0.7 states it in both.

`context_voice` now covers ten matched active/passive comparisons, including
the two original towel comparisons. `target_voice` covers two comparisons.
Both remain wording variants inside their scene and contrast design. Family,
skill and scene weight shares remain fixed.

The [implemented wording revisions](wording_revision_proposals.md) clarify
paint thickness, inside tray bottoms and non-overlapping tile layouts.

## Added contrast designs

Version `0.5-size-contrast-design-pilot` adds eight pairs to v0.4's 55. All
earlier prompts, gold evidence, diagnostic annotations and matched controls
are preserved. The new pairs remain in their source scenes and carry
`source_pair_id` and `contrast_design_id`.

| New pair | Source | Additional contrast |
| --- | --- | --- |
| S01f | S01d | Swap the tile roles while keeping narrower fixed. |
| S02k | S02a | Swap which aligned object sticks out past the other. |
| S04f | S04b | Swap which plate has the larger diameter; retain circumference targets. |
| S05h | S05c | Swap which square napkin has greater area; retain covering targets. |
| S06l | S06a | Swap rug entities in the targets while keeping less floor area fixed. |
| S03e | S03a | Rotate one pencil and break the other's tip off; swap action assignments. |
| S07g | S07c | Thin one tile and narrow the other; swap action assignments and compare top areas. |
| S08h | S08c | Cut both sheets, keep both halves of one and discard half of the other; swap assignments. |

The action-assignment pairs have entity-swap targets too. The v0.5 suite
had **37 context variable-swap pairs** and **7 target variable-swap pairs**;
all seven target-swap pairs also have context swaps. Counts are paired rows,
including shared contexts rendered with different targets.

Each scene now averages its **contrast designs equally**, then averages
wording variants within each design. For example, the rug scene gives half
its weight to four comparative-target variants and half to the new target
entity-swap variant. Adding paraphrases therefore does not increase a design's
influence. Context manipulation and target contrast define the design label;
the leftover-tile inventory inference has its own design. Skill and scene
shares remain fixed; item shares within affected scenes change. Prior releases
without design metadata retain their original scoring hierarchy when rescored.

## Matched wording controls

Version `0.4-size-skill-balanced-pilot` adds ten paired variants to the
45 [annotated pairs](../ANNOTATIONS.md) from v0.3. The original prompts and
gold evidence are unchanged. Each new pair shares the original's scene and
exact targets. The two IDs point to one another through `matched_pair_id`.

| Context field | Original pairs | New pairs | What changes |
| --- | --- | --- | --- |
| `reference_edge` | S02e, S02h | S02i, S02j | Align the boards on the right instead of the left and read the opposite edge. |
| `context_voice` | S05a, S05e (active) | S05f, S05g (passive) | The covered towel becomes the grammatical subject. |
| `width_comparative` | S06a, S06g | S06j, S06k | Reverse the rug subjects and replace wider with narrower. |
| `clause_order` | S07a, S07b | S07e, S07f | Move the board or book comparison before the matching dimensions. |
| `tile_count_basis` | S08d, S08e | S08f, S08g | Compare leftover tiles. With identical starting packs and no waste, fewer left means more used. |

For the blue towel targets compare **S05a (active) with S05f (passive)**.
For the red towel targets compare **S05e (active) with S05g (passive)**.
Each comparison preserves which towel covers the other in each context.
In v0.4 the label described the main covering clause on these four pairs.
The v0.6 release extends voice comparisons to the scenes listed above.

Both scoring methods report each wording field separately over its tagged pairs.
The patio contrast adds an inventory inference, so a difference there may
reflect reasoning about leftovers as well as wording. The ten new pairs
redistribute weight within six scenes. Use the release hash when comparing
scores. The current v0.8 scorer requires likelihoods for all 91 pairs.

## Skills and weights

The scoring hierarchy is **family → skill → sub-scenario → scene → contrast design → paired variant**.
Length (`1d_extent`), `area`, and `volume` each receive 1/3 of the size score. Each has
four equally weighted skills, so every active skill receives **8.33% (1/12)**.
Sub-scenarios share their skill's weight equally; everyday scenes share their sub-scenario's
weight equally; contrast designs share a scene's weight equally, and variants share their
design's weight. Each pair averages its two directional judgments.

| Family | Skill (`skill_id`) | What it tests | Sub-scenarios | Scenes | Pairs | Size weight |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Length | `axis_comparison` | Comparative relations along the queried dimension | 5 | 5 | 6 | 8.33% |
| Length | `alignment` | Extent from endpoints against a shared reference | 5 | 5 | 11 | 8.33% |
| Length | `length_invariance` | Size changes across time, actions and fixed references, plus invariance under rotation | 7 | 15 | 26 | 8.33% |
| Length | `circular_extent_relations` | Radius, diameter, and circumference relations | 4 | 4 | 6 | 8.33% |
| Area | `covering_area` | Area from complete covering and covering predictions for similar shapes | 4 | 4 | 17 | 8.33% |
| Area | `dimension_area` | Area from in-plane dimensions with other dimensions controlled | 6 | 6 | 15 | 8.33% |
| Area | `thickness_area_dissociation` | Thickness versus surface area | 4 | 4 | 10 | 8.33% |
| Area | `area_conservation` | Tiling, rearrangement, cutting, removal and overlap | 4 | 4 | 21 | 8.33% |
| Volume | `dimension_volume` | 3D volume from controlled dimensions and similar shapes | 3 | 10 | 18 | 8.33% |
| Volume | `capacity_and_transfer` | Pouring, overflow/headroom, depth compensation, and unit filling | 3 | 8 | 16 | 8.33% |
| Volume | `volume_conservation` | Liquid transfer, clay reshaping, slicing, and cube restacking | 4 | 7 | 17 | 8.33% |
| Volume | `volume_dissociation` | Wall thickness, surface area, container height, weight, and fill fraction | 5 | 6 | 18 | 8.33% |
| **Total** | **12 skills** | | **54** | **78** | **181** | **100%** |

For example, alignment retains 1/12 whether it has five scenes or ten.
Its five current scenes each receive 1/60 of the size score. The two
target-subject variants of the pencil-endpoint scene each receive 1/120.
Adding a subject swap therefore does not increase that scene's influence.

Version `0.2-size-skill-balanced-pilot` makes the former eight broad scenario
groups explicit skills and separates their everyday scenes using
`scenario_group_id`. Matched target-subject variants remain together; the
tile rearrangement action/query contrasts also share one scene. The original 35 scenes
are authored scoring groups, not independent physical principles or samples.
That release preserved all 45 original IDs, contexts, targets and gold evidence.
The regrouping changed weights within skills.
Future scenes must declare a skill in `generate.py`'s `SCENES` mapping.

## Scoring

The shared reporter supports `--category size` and outputs family, skill, scene,
and wording-diagnostic results. Primary scoring is fixed-target context
sensitivity using all four conditional likelihoods; ties count as incorrect.
Completion choice is available separately with the same design weights.

```bash
python3 data/physical_relations_pilot/report.py \
  --category size \
  --scores /path/to/size_likelihoods.jsonl \
  --output-dir /path/to/new_size_report
```

The local model evaluator also accepts `--category size` and snapshots the size
generator, manifest, and pairs. Adding scoring support does not run inference.

## Design constraints

- Qualitative only; no digits or unit conversions.
- Comparative extent and area, separate from fit and path-obstruction tasks.
- Contexts ≤20 words with a pairwise length difference ≤2 words; targets ≤12 words with a difference ≤2 words.
- Exact word-bag role swaps, reversed target subjects, boundary-safe negation, reverse observable predictions, and dimension dissociations test robustness within skills.

## Regeneration

From the repository root:

```bash
python3 data/physical_relations_pilot/size/generate.py
```
