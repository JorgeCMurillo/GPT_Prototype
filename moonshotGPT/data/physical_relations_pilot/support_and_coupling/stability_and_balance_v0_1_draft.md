# Stability and balance family draft — v0.1 (60 pairs)

Unscored design draft for `stability_and_balance`, one of four planned families in the `support_and_coupling` category (`gravity_support`, `stability_and_balance`, `attachment_and_contact`, `containment_transport`).

- **Weighting:** `category (support_and_coupling) → family (stability_and_balance, 1/4) → skill_id (1/4 each) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`.
- **Scope:** Fundamental 1-step rotational equilibrium, static balance, and comparative stability where bottom support contact is already present—center of mass vs. overhang, centered vs. redundant plank support *(deferred from `gravity_support`)*, seesaw weight & lever-distance torque, off-center pedestal loading, comparative base-width & center-of-gravity height stability, and crossed-cue stability dissociations. Zero fasteners; zero air-gap/side-only support contrasts; zero 50/50 or unknown-friction boundaries; zero ambiguous bare `"loose"`; includes explicit context-negation and matched target-negation controls.
- **Length caps:** Contexts `<= 20` words (all authored items 13–20w, `|C1 - C2| <= 2`); targets `<= 12` words (all 4–11w, `|T1 - T2| <= 2`).
- **Inventory:** 4 skills, 11 balanced sub-scenarios (`subscenario_id`), 24 distinct everyday scenes, 60 minimal pairs (26 core + 34 linguistic/negation/target controls across `context_voice`, `clause_order`, `context_synonym`, `target_synonym`, `context_negation`, `target_negation`, `target_polarity`, `tense`, and `target_contrast`).

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Sub-scenario share of skill | IDs | Pairs |
| --- | --- | ---: | --- | ---: |
| `center_of_mass_and_overhang` | `uniform_overhang`, `centered_vs_redundant_support`, `weighted_end_overhang` | 1/3 each | `B01a–B03f` | 19 |
| `balance_and_tipping_geometry` | `seesaw_weight_balance`, `lever_distance_torque`, `off_center_pedestal_load` | 1/3 each | `B04a–B06f` | 17 |
| `stability_cue_dissociation` | `size_vs_weight_seesaw_alignment`, `weight_vs_overhang_alignment`, `mass_distribution_vs_visual_length` | 1/3 each | `B07a–B09d` | 16 |
| `comparative_stability` | `base_width_stability`, `center_of_gravity_height` | 1/2 each | `B10a–B11d` | 8 |
| **Total** | **11 sub-scenarios (24 distinct scenes)** | | | **60** |

---

## Skill 1: `center_of_mass_and_overhang` (`B01a–B03f`, 3 sub-scenarios, 19 pairs)

### Sub-scenario 1.1: `uniform_overhang` (6 pairs)

### B01a (`uniform_overhang` | `shelf_brick_overhang` | `state_swap__concept_swap` | `forward` | `geometric_reasoning` | `context_voice=active` | `target_form=affirmative` | `tense=present` | `matched=B01c,B01e,B01f`)
- **C1:** Mia holds a uniform brick mostly on a shelf, then releases the brick.
- **C2:** Mia holds a uniform brick mostly past a shelf edge, then releases the brick.
- **T1:** The brick stays flat.
- **T2:** The brick tips off.
- **Notes:** 13w / 14w; 4w / 4w. Clean 1-object overhang contrast; `uniform` and `mostly on / mostly past` isolate center-of-mass placement; paired with `B01c`, `B01e`, and `B01f`.

### B01b (`uniform_overhang` | `counter_tray_overhang_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `geometric_reasoning`)
- **C1:** Ben releases a uniform brass tray across a counter edge. The tray stays flat.
- **C2:** Ben releases a uniform brass tray across a counter edge. The tray falls off.
- **T1:** Most of the tray rested on the counter.
- **T2:** Most of the tray hung past the edge.
- **Notes:** 14w / 14w; 8w / 8w. Clean 1-object reverse diagnostic in a kitchen scene.

### B01c (`uniform_overhang` | `shelf_brick_overhang` | `state_swap__concept_swap` | `forward` | `geometric_reasoning` | `control=context_voice` | `context_voice=passive` | `matched=B01a`)
- **C1:** A uniform brick is held mostly on a shelf by Mia, then released.
- **C2:** A uniform brick is held mostly past a shelf edge by Mia, then released.
- **T1:** The brick stays flat.
- **T2:** The brick tips off.
- **Notes:** 13w / 14w; 4w / 4w. Matched passive-voice twin of `B01a`, holding targets fixed.

### B01d (`uniform_overhang` | `counter_tray_overhang_reverse` | `outcome_negation__concept_swap` | `reverse_diagnostic` | `geometric_reasoning` | `control=context_negation`)
- **C1:** Ben releases a uniform brass tray across a counter edge. The tray falls off.
- **C2:** Ben releases a uniform brass tray across a counter edge. The tray does not fall off.
- **T1:** Most of the tray hung past the edge.
- **T2:** Most of the tray rested on the counter.
- **Notes:** 14w / 16w; 8w / 8w. Reverse diagnostic with explicit context negation (`falls off` ↔ `does not fall off`).

### B01e (`uniform_overhang` | `shelf_brick_overhang` | `state_swap__target_negation` | `forward` | `geometric_reasoning` | `control=target_negation` | `target_form=negated` | `matched=B01a`)
- **C1:** Mia holds a uniform brick mostly on a shelf, then releases the brick.
- **C2:** Mia holds a uniform brick mostly past a shelf edge, then releases the brick.
- **T1:** The brick does not tip off.
- **T2:** The brick tips off.
- **Notes:** 13w / 14w; 6w / 4w. Matched `target_negation` twin of `B01a` (`does not tip off` vs. `stays flat`), holding contexts fixed.

### B01f (`uniform_overhang` | `shelf_brick_overhang` | `state_swap__concept_swap` | `forward` | `geometric_reasoning` | `control=tense` | `tense=past` | `matched=B01a`)
- **C1:** Mia held a uniform brick mostly on a shelf, then released the brick.
- **C2:** Mia held a uniform brick mostly past a shelf edge, then released the brick.
- **T1:** The brick stayed flat.
- **T2:** The brick tipped off.
- **Notes:** 13w / 14w; 4w / 4w. Matched past-tense narrative twin of `B01a`.

### Sub-scenario 1.2: `centered_vs_redundant_support` (7 pairs)

### B02a (`centered_vs_redundant_support` | `plank_redundant_middle_block` | `state_swap__concept_swap` | `forward` | `geometric_reasoning` | `context_voice=active` | `matched=B02c,B02e,B02f`)
- **C1:** A uniform plank rests on two end stools and a wide center block. Eva removes one stool.
- **C2:** A uniform plank spans only two end stools, with empty air below. Eva removes one stool.
- **T1:** The plank stays level.
- **T2:** The plank tips down.
- **Notes:** 17w / 16w; 4w / 4w. Deferred from `gravity_support`: `wide center block` keeps center of mass strictly supported when one end stool is removed; paired with `B02c`, `B02e`, and `B02f`.

### B02b (`centered_vs_redundant_support` | `wide_block_tray_center_vs_end` | `state_swap__concept_swap` | `forward` | `geometric_reasoning` | `target_form=affirmative` | `matched=B02d`)
- **C1:** Lee holds a uniform tray with its center on a wide block, then releases the tray.
- **C2:** Lee holds a uniform tray with only one end on a wide block, then releases the tray.
- **T1:** The tray stays balanced.
- **T2:** The tray falls off.
- **Notes:** 16w / 17w; 4w / 4w. Clean 1-object contrast isolating centered single support vs. single-end support; paired with `B02d`.

### B02c (`centered_vs_redundant_support` | `plank_redundant_middle_block` | `state_swap__concept_swap` | `forward` | `geometric_reasoning` | `control=context_voice` | `context_voice=passive` | `matched=B02a`)
- **C1:** A uniform plank rests on two end stools and a wide center block. One stool is removed by Eva.
- **C2:** A uniform plank spans only two end stools, with empty air below. One stool is removed by Eva.
- **T1:** The plank stays level.
- **T2:** The plank tips down.
- **Notes:** 19w / 18w; 4w / 4w. Matched passive-voice twin of `B02a`, holding targets fixed.

### B02d (`centered_vs_redundant_support` | `wide_block_tray_center_vs_end` | `state_swap__target_negation` | `forward` | `geometric_reasoning` | `control=target_negation` | `target_form=negated` | `matched=B02b`)
- **C1:** Lee holds a uniform tray with its center on a wide block, then releases the tray.
- **C2:** Lee holds a uniform tray with only one end on a wide block, then releases the tray.
- **T1:** The tray does not fall off.
- **T2:** The tray falls off.
- **Notes:** 16w / 17w; 6w / 4w. Matched `target_negation` twin of `B02b` (`does not fall off` vs. `stays balanced`), holding contexts fixed.

### B02e (`centered_vs_redundant_support` | `plank_redundant_middle_block` | `state_swap__concept_swap` | `forward` | `geometric_reasoning` | `control=context_synonym` | `matched=B02a`)
- **C1:** A uniform plank rests on two end stools and a wide center block. Eva slides one stool out.
- **C2:** A uniform plank spans only two end stools, with empty air below. Eva slides one stool out.
- **T1:** The plank stays level.
- **T2:** The plank tips down.
- **Notes:** 18w / 17w; 4w / 4w. Matched `context_synonym` twin of `B02a` isolating `slides ... out` vs. `removes`, holding targets fixed.

### B02f (`centered_vs_redundant_support` | `plank_redundant_middle_block` | `state_swap__concept_swap` | `forward` | `geometric_reasoning` | `control=target_synonym` | `matched=B02a`)
- **C1:** A uniform plank rests on two end stools and a wide center block. Eva removes one stool.
- **C2:** A uniform plank spans only two end stools, with empty air below. Eva removes one stool.
- **T1:** The plank remains flat.
- **T2:** The plank drops downward.
- **Notes:** 17w / 16w; 4w / 4w. Matched `target_synonym` twin of `B02a` (`remains flat` / `drops downward` vs. `stays level` / `tips down`), holding contexts fixed.

### B02g (`centered_vs_redundant_support` | `plank_oak_pine_support_swap` | `role_swap__concept_swap` | `forward` | `geometric_reasoning` | `clause_order=distractor_first`)
- **C1:** A uniform plank rests across the oak end block and the wide pine center block. Eva removes the oak block.
- **C2:** A uniform plank rests across the pine end block and the wide oak center block. Eva removes the oak block.
- **T1:** The plank stays level.
- **T2:** The plank tips down.
- **Notes:** 20w / 20w; 4w / 4w. Exact context word-bag swap (`oak` ↔ `pine`); removing the end block leaves the wide center support intact, while removing the center block drops the plank.

### Sub-scenario 1.3: `weighted_end_overhang` (6 pairs)

### B03a (`weighted_end_overhang` | `counter_board_kettle_end` | `state_swap__concept_swap` | `forward` | `physical_relation` | `matched=B03d,B03e`)
- **C1:** A light board lies half off a counter. Ana sets a heavy kettle on the counter end.
- **C2:** A light board lies half off a counter. Ana sets a heavy kettle on the hanging end.
- **T1:** The board stays flat.
- **T2:** The board falls off.
- **Notes:** 17w / 17w; 4w / 4w. Midpoint at counter edge makes heavy kettle placement strictly decisive for center of mass; paired with `B03d` and `B03e`.

### B03b (`weighted_end_overhang` | `bench_plank_brick_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `physical_relation`)
- **C1:** A light plank rests half off a bench. Adding a heavy brick to one end keeps the plank flat.
- **C2:** A light plank rests half off a bench. Adding a heavy brick to one end tips the plank off.
- **T1:** The brick was set on the bench end.
- **T2:** The brick was set on the overhanging end.
- **Notes:** 19w / 19w; 8w / 8w. Reverse diagnostic on weighted-end overhang in a workshop scene.

### B03c (`weighted_end_overhang` | `bench_plank_brick_reverse` | `outcome_negation__concept_swap` | `reverse_diagnostic` | `physical_relation` | `control=context_negation`)
- **C1:** A light plank lies half off a bench. Set on one end, a heavy brick tips the plank.
- **C2:** A light plank lies half off a bench. Set on one end, a heavy brick does not tip the plank.
- **T1:** The brick was set on the overhanging end.
- **T2:** The brick was set on the bench end.
- **Notes:** 18w / 20w; 8w / 8w. Reverse diagnostic with explicit context negation (`tips` ↔ `does not tip`).

### B03d (`weighted_end_overhang` | `counter_board_kettle_end` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=context_synonym` | `matched=B03a`)
- **C1:** A light board lies half off a counter. Ana places a heavy kettle on the counter end.
- **C2:** A light board lies half off a counter. Ana places a heavy kettle on the overhanging end.
- **T1:** The board stays flat.
- **T2:** The board falls off.
- **Notes:** 17w / 17w; 4w / 4w. Matched `context_synonym` twin of `B03a` (`places` / `overhanging` vs. `sets` / `hanging`), holding targets fixed.

### B03e (`weighted_end_overhang` | `counter_board_kettle_end` | `state_swap__concept_swap` | `forward` | `physical_relation` | `control=target_synonym` | `matched=B03a`)
- **C1:** A light board lies half off a counter. Ana sets a heavy kettle on the counter end.
- **C2:** A light board lies half off a counter. Ana sets a heavy kettle on the hanging end.
- **T1:** The board holds steady.
- **T2:** The board tumbles off.
- **Notes:** 17w / 17w; 4w / 4w. Matched `target_synonym` twin of `B03a` (`holds steady` / `tumbles off` vs. `stays flat` / `falls off`), holding contexts fixed.

### B03f (`weighted_end_overhang` | `table_board_sponge_brick_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `clause_order=distractor_first`)
- **C1:** Half off a table, a light board has a sponge on its hanging end, a brick on its table end.
- **C2:** Half off a table, a light board has a brick on its hanging end, a sponge on its table end.
- **T1:** The board stays flat.
- **T2:** The board tips off.
- **Notes:** 20w / 20w; 4w / 4w. Exact context word-bag swap (`sponge` ↔ `brick`); distractor-first clause order on a single light board.

---

## Skill 2: `balance_and_tipping_geometry` (`B04a–B06f`, 3 sub-scenarios, 17 pairs)

### Sub-scenario 2.1: `seesaw_weight_balance` (5 pairs)

### B04a (`seesaw_weight_balance` | `seesaw_owner_crates_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `tense=present` | `matched=B04d,B04e`)
- **C1:** Eli's crate is heavier than Cora's. Nia sets them at opposite ends of a centered seesaw.
- **C2:** Cora's crate is heavier than Eli's. Nia sets them at opposite ends of a centered seesaw.
- **T1:** Eli's end tilts down while Cora's end rises.
- **T2:** Cora's end tilts down while Eli's end rises.
- **Notes:** 16w / 16w; 8w / 8w. Exact word-bag swap (`Eli's` ↔ `Cora's`) in both contexts and 2-entity targets; owner labels prevent material-weight priors; paired with `B04d` and `B04e`.

### B04b (`seesaw_weight_balance` | `beam_buckets_weight_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `physical_relation` | `target_polarity=heavier` | `matched=B04c`)
- **C1:** At opposite ends of a centered balance beam, the amber bucket drops while the cobalt bucket rises.
- **C2:** At opposite ends of a centered balance beam, the cobalt bucket drops while the amber bucket rises.
- **T1:** The amber bucket is heavier than the cobalt bucket.
- **T2:** The cobalt bucket is heavier than the amber bucket.
- **Notes:** 17w / 17w; 9w / 9w. Reverse diagnostic; exact word-bag swap (`amber` ↔ `cobalt`) in both contexts and 2-entity targets; paired with `B04c`.

### B04c (`seesaw_weight_balance` | `beam_buckets_weight_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `physical_relation` | `control=target_polarity` | `target_polarity=lighter` | `matched=B04b`)
- **C1:** At opposite ends of a centered balance beam, the amber bucket drops while the cobalt bucket rises.
- **C2:** At opposite ends of a centered balance beam, the cobalt bucket drops while the amber bucket rises.
- **T1:** The cobalt bucket is lighter than the amber bucket.
- **T2:** The amber bucket is lighter than the cobalt bucket.
- **Notes:** 17w / 17w; 9w / 9w. Matched `target_polarity` twin of `B04b` (`lighter` vs. `heavier`), holding contexts fixed.

### B04d (`seesaw_weight_balance` | `seesaw_owner_crates_swap` | `role_swap__concept_swap` | `forward` | `physical_relation` | `matched=B04a`)
- **C1:** Eli's crate is heavier than Cora's. Nia sets them at opposite ends of a centered seesaw.
- **C2:** Cora's crate is heavier than Eli's. Nia sets them at opposite ends of a centered seesaw.
- **T1:** Eli's end tilts down.
- **T2:** Eli's end rises up.
- **Notes:** 16w / 16w; 4w / 4w. Matched `(ctx_wb, tgt_concept)` twin of `B04a`, holding `Eli's end` fixed and flipping its outcome.

### B04e (`seesaw_weight_balance` | `seesaw_owner_crates_swap` | `role_swap__variable_swap` | `forward` | `physical_relation` | `control=tense` | `tense=past` | `matched=B04a`)
- **C1:** Eli's crate was heavier than Cora's. Nia set them at opposite ends of a centered seesaw.
- **C2:** Cora's crate was heavier than Eli's. Nia set them at opposite ends of a centered seesaw.
- **T1:** Eli's end tilted down while Cora's end rose.
- **T2:** Cora's end tilted down while Eli's end rose.
- **Notes:** 16w / 16w; 8w / 8w. Matched past-tense narrative twin of `B04a`, preserving exact word-bag swaps in contexts and 2-entity targets.

### Sub-scenario 2.2: `lever_distance_torque` (6 pairs)

### B05a (`lever_distance_torque` | `seesaw_bricks_slide_swap` | `action_swap__variable_swap` | `forward` | `geometric_reasoning` | `context_voice=active` | `target_polarity=tilts_down` | `matched=B05c,B05d,B05e`)
- **C1:** Identical bricks balance at opposite ends of a centered seesaw. Sam slides the left brick inward.
- **C2:** Identical bricks balance at opposite ends of a centered seesaw. Sam slides the right brick inward.
- **T1:** The right end tilts down.
- **T2:** The left end tilts down.
- **Notes:** 16w / 16w; 5w / 5w. Crisp 1-action lever-distance shift on an initially balanced seesaw; paired with `B05c`, `B05d`, and `B05e`.

### B05b (`lever_distance_torque` | `beam_pots_distance_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `geometric_reasoning` | `target_polarity=farther` | `matched=B05f`)
- **C1:** Identical pots sit on opposite sides of a centered beam. The white pot drops; the black pot rises.
- **C2:** Identical pots sit on opposite sides of a centered beam. The black pot drops; the white pot rises.
- **T1:** The white pot sits farther from the middle.
- **T2:** The black pot sits farther from the middle.
- **Notes:** 18w / 18w; 8w / 8w. Reverse diagnostic inferring lever distance from tilt with identical weights; exact context word-bag swap (`white` ↔ `black`); paired with `B05f`.

### B05c (`lever_distance_torque` | `seesaw_bricks_slide_swap` | `action_swap__variable_swap` | `forward` | `geometric_reasoning` | `control=context_voice` | `context_voice=passive` | `matched=B05a`)
- **C1:** Identical bricks balance at opposite ends of a centered seesaw. The left brick is slid inward by Sam.
- **C2:** Identical bricks balance at opposite ends of a centered seesaw. The right brick is slid inward by Sam.
- **T1:** The right end tilts down.
- **T2:** The left end tilts down.
- **Notes:** 18w / 18w; 5w / 5w. Matched passive-voice twin of `B05a`, holding targets fixed.

### B05d (`lever_distance_torque` | `seesaw_bricks_slide_swap` | `action_swap__variable_swap` | `forward` | `geometric_reasoning` | `control=context_synonym` | `matched=B05a`)
- **C1:** Identical bricks balance at opposite ends of a centered seesaw. Sam shifts the left brick toward the center.
- **C2:** Identical bricks balance at opposite ends of a centered seesaw. Sam shifts the right brick toward the center.
- **T1:** The right end tilts down.
- **T2:** The left end tilts down.
- **Notes:** 18w / 18w; 5w / 5w. Matched `context_synonym` twin of `B05a` (`shifts ... toward the center` vs. `slides ... inward`), holding targets fixed.

### B05e (`lever_distance_torque` | `seesaw_bricks_slide_swap` | `action_swap__variable_swap` | `forward` | `geometric_reasoning` | `control=target_polarity` | `target_polarity=rises` | `matched=B05a`)
- **C1:** Identical bricks balance at opposite ends of a centered seesaw. Sam slides the left brick inward.
- **C2:** Identical bricks balance at opposite ends of a centered seesaw. Sam slides the right brick inward.
- **T1:** The left end rises up.
- **T2:** The right end rises up.
- **Notes:** 16w / 16w; 5w / 5w. Matched `target_polarity` twin of `B05a`, querying which end rises up on identical contexts.

### B05f (`lever_distance_torque` | `beam_pots_distance_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `geometric_reasoning` | `control=target_polarity` | `target_polarity=closer` | `matched=B05b`)
- **C1:** Identical pots sit on opposite sides of a centered beam. The white pot drops; the black pot rises.
- **C2:** Identical pots sit on opposite sides of a centered beam. The black pot drops; the white pot rises.
- **T1:** The black pot sits closer to the middle.
- **T2:** The white pot sits closer to the middle.
- **Notes:** 18w / 18w; 8w / 8w. Matched `target_polarity` twin of `B05b` (`closer to` vs. `farther from`), holding contexts fixed.

### Sub-scenario 2.3: `off_center_pedestal_load` (6 pairs)

### B06a (`off_center_pedestal_load` | `cafe_table_toolbox_load` | `state_swap__concept_swap` | `forward` | `geometric_reasoning` | `context_voice=active` | `target_form=affirmative` | `matched=B06c,B06e,B06f`)
- **C1:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the center.
- **C2:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the edge.
- **T1:** The tabletop stays level.
- **T2:** The tabletop tips sideways.
- **Notes:** 18w / 18w; 4w / 4w. The tabletop rests freely on the post. Only the load at the edge tips it. Paired with `B06c`, `B06e`, and `B06f`.

### B06b (`off_center_pedestal_load` | `pedestal_tray_pitcher_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `geometric_reasoning`)
- **C1:** A light tray balances on a narrow stand. Setting a heavy pitcher on top leaves the tray level.
- **C2:** A light tray balances on a narrow stand. Setting a heavy pitcher on top tips the tray sideways.
- **T1:** The pitcher sat over the center.
- **T2:** The pitcher sat near the edge.
- **Notes:** 18w / 18w; 6w / 6w. Reverse diagnostic on pedestal stability in a dining scene.

### B06c (`off_center_pedestal_load` | `cafe_table_toolbox_load` | `state_swap__concept_swap` | `forward` | `geometric_reasoning` | `control=context_voice` | `context_voice=passive` | `matched=B06a`)
- **C1:** A light tabletop rests freely on a narrow center post. A heavy toolbox is set at the center by Dan.
- **C2:** A light tabletop rests freely on a narrow center post. A heavy toolbox is set at the edge by Dan.
- **T1:** The tabletop stays level.
- **T2:** The tabletop tips sideways.
- **Notes:** 20w / 20w; 4w / 4w. Matched passive-voice twin of `B06a`, holding targets fixed.

### B06d (`off_center_pedestal_load` | `pedestal_tray_pitcher_reverse` | `outcome_negation__concept_swap` | `reverse_diagnostic` | `geometric_reasoning` | `control=context_negation`)
- **C1:** A light tray balances on a narrow stand. When Mia sets a heavy pitcher down, the tray tips.
- **C2:** A light tray balances on a narrow stand. When Mia sets a heavy pitcher down, the tray does not tip.
- **T1:** The pitcher sat near the edge.
- **T2:** The pitcher sat over the center.
- **Notes:** 18w / 20w; 6w / 6w. Reverse diagnostic with explicit context negation (`tips` ↔ `does not tip`).

### B06e (`off_center_pedestal_load` | `cafe_table_toolbox_load` | `state_swap__target_negation` | `forward` | `geometric_reasoning` | `control=target_negation` | `target_form=negated` | `matched=B06a`)
- **C1:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the center.
- **C2:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the edge.
- **T1:** The tabletop does not tip.
- **T2:** The tabletop tips sideways.
- **Notes:** 18w / 18w; 5w / 4w. Matched `target_negation` twin of `B06a` (`does not tip` vs. `stays level`), holding contexts fixed.

### B06f (`off_center_pedestal_load` | `cafe_table_toolbox_load` | `state_swap__concept_swap` | `forward` | `geometric_reasoning` | `control=target_synonym` | `matched=B06a`)
- **C1:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the center.
- **C2:** A light tabletop rests freely on a narrow center post. Dan sets a heavy toolbox at the edge.
- **T1:** The tabletop remains steady.
- **T2:** The tabletop tilts sideways.
- **Notes:** 18w / 18w; 4w / 4w. Matched `target_synonym` twin of `B06a` (`remains steady` / `tilts sideways` vs. `stays level` / `tips sideways`), holding contexts fixed.

---

## Skill 3: `stability_cue_dissociation` (`B07a–B09d`, 3 sub-scenarios, 16 pairs)

### Sub-scenario 3.1: `size_vs_weight_seesaw_alignment` (7 pairs)

### B07a (`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=aligned` | `clause_order=heavy_first` | `matched=B07b,B07g`)
- **C1:** Opposite ends of a centered seesaw hold a big heavy gold cube and a small light silver cube.
- **C2:** Opposite ends of a centered seesaw hold a big heavy silver cube and a small light gold cube.
- **T1:** The gold cube drops while the silver cube rises.
- **T2:** The silver cube drops while the gold cube rises.
- **Notes:** 18w / 18w; 9w / 9w. Aligned half of matched competing-cue pair (`big` agrees with `heavy`); exact word-bag swap (`gold` ↔ `silver`) in contexts and targets.

### B07b (`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=conflicting` | `clause_order=heavy_first` | `matched=B07a,B07e,B07f`)
- **C1:** Opposite ends of a centered seesaw hold a small heavy gold cube and a big light silver cube.
- **C2:** Opposite ends of a centered seesaw hold a small heavy silver cube and a big light gold cube.
- **T1:** The gold cube drops while the silver cube rises.
- **T2:** The silver cube drops while the gold cube rises.
- **Notes:** 18w / 18w; 9w / 9w. Conflicting twin of `B07a`: flips only `big` ↔ `small` across identical word bag and targets (`small heavy` beats `big light`); paired with `B07e` and `B07f`.

### B07c (`size_vs_weight_seesaw_alignment` | `beam_small_big_box_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `property_dissociation` | `cue_design=crossed_dimensions` | `target_polarity=heavier` | `matched=B07d`)
- **C1:** At opposite ends of a centered beam, the small box drops while the big box rises.
- **C2:** At opposite ends of a centered beam, the big box drops while the small box rises.
- **T1:** The small box is heavier than the big box.
- **T2:** The big box is heavier than the small box.
- **Notes:** 16w / 16w; 9w / 9w. Reverse diagnostic dissociating weight from visual size; exact word-bag swap (`small` ↔ `big`) in both contexts and targets; paired with `B07d`.

### B07d (`size_vs_weight_seesaw_alignment` | `beam_small_big_box_reverse` | `role_swap__variable_swap` | `reverse_diagnostic` | `property_dissociation` | `cue_design=crossed_dimensions` | `control=target_polarity` | `target_polarity=lighter` | `matched=B07c`)
- **C1:** At opposite ends of a centered beam, the small box drops while the big box rises.
- **C2:** At opposite ends of a centered beam, the big box drops while the small box rises.
- **T1:** The big box is lighter than the small box.
- **T2:** The small box is lighter than the big box.
- **Notes:** 16w / 16w; 9w / 9w. Matched `target_polarity` twin of `B07c` (`lighter` vs. `heavier`), holding contexts fixed.

### B07e (`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=conflicting` | `control=clause_order` | `clause_order=distractor_first` | `matched=B07b,B07g`)
- **C1:** Opposite ends of a centered seesaw hold a big light silver cube and a small heavy gold cube.
- **C2:** Opposite ends of a centered seesaw hold a big light gold cube and a small heavy silver cube.
- **T1:** The gold cube drops while the silver cube rises.
- **T2:** The silver cube drops while the gold cube rises.
- **Notes:** 18w / 18w; 9w / 9w. Matched `clause_order` (`distractor_first`) twin of `B07b`, placing the misleading `big light` cube first with identical word bag and targets.

### B07f (`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | `role_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=conflicting` | `matched=B07b`)
- **C1:** Opposite ends of a centered seesaw hold a small heavy gold cube and a big light silver cube.
- **C2:** Opposite ends of a centered seesaw hold a small heavy silver cube and a big light gold cube.
- **T1:** The gold cube drops down.
- **T2:** The gold cube rises up.
- **Notes:** 18w / 18w; 5w / 5w. Matched `(ctx_wb, tgt_concept)` conflicting twin of `B07b`, holding `gold cube` fixed and flipping its outcome.

### B07g (`size_vs_weight_seesaw_alignment` | `seesaw_size_weight_cubes` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=aligned` | `control=clause_order` | `clause_order=distractor_first` | `matched=B07a,B07e`)
- **C1:** Opposite ends of a centered seesaw hold a small light silver cube and a big heavy gold cube.
- **C2:** Opposite ends of a centered seesaw hold a small light gold cube and a big heavy silver cube.
- **T1:** The gold cube drops while the silver cube rises.
- **T2:** The silver cube drops while the gold cube rises.
- **Notes:** 18w / 18w; 9w / 9w. The light cube comes first. The big heavy cube drops as in `B07a`. Compare `B07e` with the same order and reversed sizes.

### Sub-scenario 3.2: `weight_vs_overhang_alignment` (5 pairs)

### B08a (`weight_vs_overhang_alignment` | `shelf_heavy_light_bar` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=aligned` | `matched=B08b`)
- **C1:** Eva holds a heavy uniform bar mostly past a shelf edge, then releases the bar.
- **C2:** Eva holds a light uniform bar mostly on a shelf, then releases the bar.
- **T1:** The bar tips off.
- **T2:** The bar stays flat.
- **Notes:** 15w / 14w; 4w / 4w. Aligned half of matched 1-object competing-cue pair (`heavy` agrees with `mostly past` / tipping; mirrors `S12i`).

### B08b (`weight_vs_overhang_alignment` | `shelf_heavy_light_bar` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=conflicting` | `target_form=affirmative` | `matched=B08a,B08d,B08e`)
- **C1:** Eva holds a light uniform bar mostly past a shelf edge, then releases the bar.
- **C2:** Eva holds a heavy uniform bar mostly on a shelf, then releases the bar.
- **T1:** The bar tips off.
- **T2:** The bar stays flat.
- **Notes:** 15w / 14w; 4w / 4w. Conflicting twin of `B08a`: flips only `heavy` ↔ `light` (`light` mostly past still tips; `heavy` mostly on still stays flat); paired with `B08d` and `B08e`.

### B08c (`weight_vs_overhang_alignment` | `counter_foam_iron_brick` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=crossed_dimensions`)
- **C1:** Leo holds a light uniform foam brick mostly past a counter edge, then releases the brick.
- **C2:** Leo holds a heavy uniform iron brick mostly on a counter, then releases the brick.
- **T1:** The brick falls off.
- **T2:** The brick stays flat.
- **Notes:** 16w / 15w; 4w / 4w. Clean 1-object conflicting contrast in a kitchen scene: the light foam brick falls off while the heavy iron brick stays flat.

### B08d (`weight_vs_overhang_alignment` | `shelf_heavy_light_bar` | `state_swap__target_negation` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=conflicting` | `control=target_negation` | `target_form=negated` | `matched=B08b`)
- **C1:** Eva holds a light uniform bar mostly past a shelf edge, then releases the bar.
- **C2:** Eva holds a heavy uniform bar mostly on a shelf, then releases the bar.
- **T1:** The bar tips off.
- **T2:** The bar does not tip off.
- **Notes:** 15w / 14w; 4w / 6w. Matched `target_negation` twin of `B08b` (`does not tip off` vs. `stays flat`), holding contexts fixed.

### B08e (`weight_vs_overhang_alignment` | `shelf_heavy_light_bar` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=cue_alignment` | `alignment=conflicting` | `control=target_synonym` | `matched=B08b`)
- **C1:** Eva holds a light uniform bar mostly past a shelf edge, then releases the bar.
- **C2:** Eva holds a heavy uniform bar mostly on a shelf, then releases the bar.
- **T1:** The bar tumbles off.
- **T2:** The bar remains flat.
- **Notes:** 15w / 14w; 4w / 4w. Matched `target_synonym` twin of `B08b` (`tumbles off` / `remains flat` vs. `tips off` / `stays flat`), holding contexts fixed.

### Sub-scenario 3.3: `mass_distribution_vs_visual_length` (4 pairs)

### B09a (`mass_distribution_vs_visual_length` | `mallet_heavy_head_shelf` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=crossed_dimensions` | `matched=B09d`)
- **C1:** A mallet's head holds nearly all its weight. Sam sets the head on a shelf, handle sticking out.
- **C2:** A mallet's head holds nearly all its weight. Sam sets the handle on a shelf, head sticking out.
- **T1:** The mallet stays on the shelf.
- **T2:** The mallet falls off the shelf.
- **Notes:** 18w / 18w; 6w / 6w. Dissociates visual overhang length (`handle sticking out`) from mass distribution (`nearly all its weight` in the head); paired with `B09d`.

### B09b (`mass_distribution_vs_visual_length` | `weighted_pole_ledge_reverse` | `outcome_swap__concept_swap` | `reverse_diagnostic` | `property_dissociation` | `cue_design=crossed_dimensions`)
- **C1:** Nearly all a pole's weight sits in its iron end. Set mostly past a ledge, the pole stays flat.
- **C2:** Nearly all a pole's weight sits in its iron end. Set mostly on a ledge, the pole tips off.
- **T1:** The heavy iron end rested on the ledge.
- **T2:** The heavy iron end hung past the ledge.
- **Notes:** 19w / 19w; 8w / 8w. Reverse diagnostic: `Nearly all` guarantees center of mass lies in the iron end, so staying flat while mostly off (or tipping while mostly on) uniquely locates it.

### B09c (`mass_distribution_vs_visual_length` | `weighted_pole_ledge_reverse` | `outcome_negation__concept_swap` | `reverse_diagnostic` | `property_dissociation` | `cue_design=crossed_dimensions` | `control=context_negation`)
- **C1:** Nearly all a pole's weight sits in its iron end. Set mostly on a ledge, it tips off.
- **C2:** Nearly all a pole's weight sits in its iron end. Set mostly on a ledge, it does not tip.
- **T1:** The heavy iron end hung past the ledge.
- **T2:** The heavy iron end rested on the ledge.
- **Notes:** 18w / 19w; 8w / 8w. Reverse diagnostic with explicit context negation (`tips off` ↔ `does not tip`).

### B09d (`mass_distribution_vs_visual_length` | `mallet_heavy_head_shelf` | `state_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=crossed_dimensions` | `control=context_synonym` | `matched=B09a`)
- **C1:** A mallet's head holds nearly all its weight. Sam sets the head on a shelf, handle overhanging.
- **C2:** A mallet's head holds nearly all its weight. Sam sets the handle on a shelf, head overhanging.
- **T1:** The mallet stays on the shelf.
- **T2:** The mallet falls off the shelf.
- **Notes:** 17w / 17w; 6w / 6w. Matched `context_synonym` twin of `B09a` isolating `overhanging` vs. `sticking out`, holding targets fixed.

---

## Skill 4: `comparative_stability` (`B10a–B11d`, 2 sub-scenarios, 8 pairs)

### Sub-scenario 4.1: `base_width_stability` (4 pairs)

### B10a (`base_width_stability` | `table_bricks_flat_vs_upright` | `role_swap__variable_swap` | `forward` | `geometric_reasoning` | `target_polarity=harder` | `matched=B10c`)
- **C1:** Two identical long bricks sit on a table: the tan brick lies flat, the gray brick stands on end.
- **C2:** Two identical long bricks sit on a table: the gray brick lies flat, the tan brick stands on end.
- **T1:** The tan brick is harder to tip than the gray brick.
- **T2:** The gray brick is harder to tip than the tan brick.
- **Notes:** 19w / 19w; 11w / 11w. Exact word-bag swap (`tan` ↔ `gray`) in both contexts and 2-entity targets; wide flat base + lower center of mass makes lying flat strictly more stable than standing on end; paired with `B10c`.

### B10b (`base_width_stability` | `grippy_tray_boxes_tilt` | `role_swap__variable_swap` | `forward` | `geometric_reasoning` | `clause_order=upright_first` | `matched=B10d`)
- **C1:** On a grippy tray, Eli's tall box stands upright and Cora's identical box lies flat. Mia tilts the tray.
- **C2:** On a grippy tray, Cora's tall box stands upright and Eli's identical box lies flat. Mia tilts the tray.
- **T1:** Eli's box tips over first.
- **T2:** Cora's box tips over first.
- **Notes:** 19w / 19w; 5w / 5w. Exact context word-bag swap (`Eli's` ↔ `Cora's`); `grippy tray` rules out sliding so the narrower upright orientation strictly reaches its critical tipping angle first; paired with `B10d`.

### B10c (`base_width_stability` | `table_bricks_flat_vs_upright` | `role_swap__variable_swap` | `forward` | `geometric_reasoning` | `control=target_polarity` | `target_polarity=easier` | `matched=B10a`)
- **C1:** Two identical long bricks sit on a table: the tan brick lies flat, the gray brick stands on end.
- **C2:** Two identical long bricks sit on a table: the gray brick lies flat, the tan brick stands on end.
- **T1:** The gray brick is easier to tip than the tan brick.
- **T2:** The tan brick is easier to tip than the gray brick.
- **Notes:** 19w / 19w; 11w / 11w. Matched `target_polarity` twin of `B10a` (`easier` vs. `harder`) with 2-entity exact-word-bag targets, holding contexts fixed.

### B10d (`base_width_stability` | `grippy_tray_boxes_tilt` | `role_swap__variable_swap` | `forward` | `geometric_reasoning` | `control=clause_order` | `clause_order=distractor_first` | `matched=B10b`)
- **C1:** On a grippy tray, Cora's identical box lies flat and Eli's tall box stands upright. Mia tilts the tray.
- **C2:** On a grippy tray, Eli's identical box lies flat and Cora's tall box stands upright. Mia tilts the tray.
- **T1:** Eli's box tips over first.
- **T2:** Cora's box tips over first.
- **Notes:** 19w / 19w; 5w / 5w. Matched `clause_order` (`distractor_first`) twin of `B10b`, placing the flatter, more stable box first with identical word bag and targets.

### Sub-scenario 4.2: `center_of_gravity_height` (4 pairs)

### B11a (`center_of_gravity_height` | `bookcases_bottom_vs_top_shelf` | `role_swap__variable_swap` | `forward` | `physical_relation` | `target_polarity=harder` | `matched=B11c`)
- **C1:** Identical tall bookcases hold equal books: the olive case on its bottom shelf, the gold case on its top shelf.
- **C2:** Identical tall bookcases hold equal books: the gold case on its bottom shelf, the olive case on its top shelf.
- **T1:** The olive bookcase is harder to tip than the gold bookcase.
- **T2:** The gold bookcase is harder to tip than the olive bookcase.
- **Notes:** 20w / 20w; 11w / 11w. Exact word-bag swap (`olive` ↔ `gold`) in both contexts and 2-entity targets; same base width and total weight, lower center of gravity strictly increases stability; paired with `B11c`.

### B11b (`center_of_gravity_height` | `grippy_board_cans_tilt` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `matched=B11d`)
- **C1:** On a grippy board, the green can is bottom-heavy and an identical navy can is top-heavy. Dan tilts the board.
- **C2:** On a grippy board, the navy can is bottom-heavy and an identical green can is top-heavy. Dan tilts the board.
- **T1:** The navy can tips over first.
- **T2:** The green can tips over first.
- **Notes:** 20w / 20w; 6w / 6w. Exact context word-bag swap (`green` ↔ `navy`); distractor-first baseline order; `grippy board` prevents sliding so the top-heavy can tips first; paired with `B11d`.

### B11c (`center_of_gravity_height` | `bookcases_bottom_vs_top_shelf` | `role_swap__variable_swap` | `forward` | `physical_relation` | `control=target_polarity` | `target_polarity=easier` | `matched=B11a`)
- **C1:** Identical tall bookcases hold equal books: the olive case on its bottom shelf, the gold case on its top shelf.
- **C2:** Identical tall bookcases hold equal books: the gold case on its bottom shelf, the olive case on its top shelf.
- **T1:** The gold bookcase is easier to tip than the olive bookcase.
- **T2:** The olive bookcase is easier to tip than the gold bookcase.
- **Notes:** 20w / 20w; 11w / 11w. Matched `target_polarity` twin of `B11a` (`easier` vs. `harder`) with 2-entity exact-word-bag targets, holding contexts fixed.

### B11d (`center_of_gravity_height` | `grippy_board_cans_tilt` | `role_swap__variable_swap` | `forward` | `physical_relation` | `clause_order=distractor_first` | `control=target_synonym` | `matched=B11b`)
- **C1:** On a grippy board, the green can is bottom-heavy and an identical navy can is top-heavy. Dan tilts the board.
- **C2:** On a grippy board, the navy can is bottom-heavy and an identical green can is top-heavy. Dan tilts the board.
- **T1:** The navy can topples first.
- **T2:** The green can topples first.
- **Notes:** 20w / 20w; 5w / 5w. Matched `target_synonym` twin of `B11b` (`topples first` vs. `tips over first`), holding contexts fixed.
