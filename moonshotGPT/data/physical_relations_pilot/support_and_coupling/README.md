# Physical relations pilot — `support_and_coupling` (`v0.5.1`)

Custom, hand-authored minimal-pair benchmark testing 1-step fundamental **gravity support**, **mechanical attachment**, **stability and balance**, and **containment and transport**, plus crossed-cue property dissociation.

## Tile and tray wording in v0.5

A01a, A01d and A01h start with tiles on a table and contrast a firm bond with edge contact. A01h now says where the blue tile stays. The v0.5.1 revision uses “smooth, flat trays” throughout G02a–e. G02a describes whether the brass tray stays in place.

Use fresh model scores for these eight pairs relative to v0.4, or just the five tray pairs relative to [v0.5](archive/v0_5/review.md). All other prompts, all keys and all weights match [v0.4](archive/v0_4/review.md).

## Brick and tabletop wording in v0.4

G06a, G06d and G06f use a brick and one box beside a step. The box and step swap roles while the action stays fixed. B06a, B06c, B06e and B06f specify a light tabletop resting freely on a narrow center post. Dan places the toolbox at the center or at the edge.

These seven pairs need fresh model scores. All other prompts, all answer keys and all weights match [v0.3](archive/v0_3/review.md).

## Wording in v0.3

In v0.3, G06f says Sam pulls the red box clear in both contexts. Only the color assignments change. In A01b and its passive counterpart A01g, the poster and chart are taped together or merely touching along an edge. These three prompts changed in v0.3. The other 250 prompts, all keys and all weights match [v0.2](archive/v0_2/review.md).

## Overview

- **Category:** `support_and_coupling` (equal 1/3 pillar alongside `fit` and `size` under `--category all`)
- **Structure:** 4 equal-weight families (`1/4` each) → 13 skills → 40 sub-scenarios → 97 distinct everyday scenes → **253 minimal pairs**
- **Hierarchy & Weighting:**
  `category → family → skill_id → subscenario_id → scenario_group_id → contrast_design_id → pair_id`
  Every child receives equal weight within its parent, so adding linguistic controls (voice, tense, synonym, polarity, clause order, target negation) never distorts scene, sub-scenario, skill, or family weights.
- **Constraints:**
  - Contexts `<= 20` words, `|C1 - C2| <= 2`
  - Targets `<= 12` words, `|T1 - T2| <= 2`
  - 100% `entailed`, qualitative only (no digits), zero multi-hop chains, zero ambiguous bare `"loose"`
  - Structured per-pair entity tracking (`gold1["evidence"]["entities"]`) + suite-level `lexicon_inventory` in `generated/manifest.json`

## Families & Skills

| Family (1/4 each) | Skill (`skill_id`) | Sub-scenarios | Scenes | Pairs | Share |
| --- | --- | ---: | ---: | ---: | ---: |
| `gravity_support` | `bottom_up_support` | 2 | 6 | 14 | 8.33% |
| `gravity_support` | `support_geometry_and_props` | 3 | 9 | 23 | 8.33% |
| `gravity_support` | `contact_vs_support_dissociation` | 3 | 6 | 19 | 8.33% |
| `attachment_and_contact` | `direct_attachment_vs_contact` | 4 | 13 | 30 | 8.33% |
| `attachment_and_contact` | `attachment_against_gravity` | 5 | 13 | 26 | 8.33% |
| `attachment_and_contact` | `contact_vs_attachment_dissociation` | 3 | 5 | 16 | 8.33% |
| `stability_and_balance` | `center_of_mass_and_overhang` | 3 | 8 | 19 | 6.25% |
| `stability_and_balance` | `balance_and_tipping_geometry` | 3 | 6 | 19 | 6.25% |
| `stability_and_balance` | `stability_cue_dissociation` | 3 | 6 | 20 | 6.25% |
| `stability_and_balance` | `comparative_stability` | 2 | 4 | 8 | 6.25% |
| `containment_transport` | `enclosure_and_transport` | 3 | 8 | 21 | 8.33% |
| `containment_transport` | `retention_and_release` | 3 | 7 | 20 | 8.33% |
| `containment_transport` | `containment_cue_dissociation` | 3 | 6 | 18 | 8.33% |
| **Total** | **13 skills** | **40** | **97** | **253** | **100.00%** |

## Swap & Linguistic Control Coverage

- **Context swaps (`ContextDiff`):** 126 exact word-bag `variable swap`, 90 `antonym`, 21 `other`, 16 `negation`
- **Target swaps (`TargetDiff`):** 104 `variable swap` (52 `exact_target_swap` + 52 `entity_selection`), 149 `concept swap` (116 `outcome_antonym` + 17 `state_antonym` + 16 `negated_outcome`)
- **Matched 1-to-1 diagnostic slices:**
  - `context_voice`: 16 `active` vs. 16 `passive`
  - `target_form`: 16 `affirmative` vs. 16 `negated`
  - `synonym_predicate`: 16 `base` vs. 16 `synonym`
  - `target_synonym`: 17 `base` vs. 17 `synonym`
  - `target_polarity`: 18 `primary` vs. 18 `converse`
  - `clause_order`: 14 `primary_first` vs. 14 `distractor_first`
  - `target_clause_order`: 19 `original` vs. 19 `reversed`
  - `cue_alignment`: 11 `aligned` vs. 11 `conflicting`
  - `tense`: 10 `present` vs. 10 `past`
  - `action_order`: 1 `attached_first` vs. 1 `unattached_first`

## Target clause order

The [active review](generated/review.md) includes 19 new variants across 13 existing scenes. A suffix of `_rev` marks the reversed wording. Match it to `source_pair_id`. For instance, B07a says “The gold cube drops while the silver cube rises.” B07a_rev says “The silver cube rises while the gold cube drops.” Both targets change in this way. Contexts and answer keys stay fixed. Tense, context order and cue alignment remain crossed wherever present.

Each variant shares the original contrast design's weight. The [v0.1 release](archive/v0_1/manifest.json) remains available for the earlier 234-pair score files. Use fresh scores for v0.2.

## Usage

```bash
# Regenerate pairs.jsonl, manifest.json, and review.md
python3 data/physical_relations_pilot/support_and_coupling/generate.py

# Run all pilot unit tests
python3 -m unittest discover -s data/physical_relations_pilot -p "test_*.py" -v

# Evaluate a local model checkpoint
python3 scripts/evaluate_physical_relations.py \
  --model /path/to/checkpoint \
  --category support_and_coupling \
  --out-dir /path/to/run_dir
```
