# Elasticity and restoring motion family draft — v0.2 (195 pairs: 124 core + 71 matched controls)

Compiled design draft for `elasticity_and_restoring_motion`, Family 4 of 6 planned families in the `physical_dynamics_pilot` domain (`gravity_and_slopes`, `buoyancy_and_density`, `fluid_drag_and_lift`, `elasticity_and_restoring_motion`, `rotation_rolling_and_pivots`, `kinematics_and_inertial_frames`). Contains 124 core scenes plus 65 base matched linguistic controls (13 per skill: `2 mention_order`, `1 context_voice=passive`, `2 synonym_predicate`, `2 target_synonym`, `2 target_form=negated`, `2 target_polarity=converse`, `2 tense=past`, including a 2×2 `cue_alignment × mention_order` grid in Skill 5).

- **Weighting:** `domain (physical_dynamics) → family (elasticity_and_restoring_motion) → skill_id (equal weight) → subscenario_id (equal weight within skill) → scenario_group_id → contrast_design_id → pair_id`. Matched controls share their parent scene's weight so adding controls never distorts scene, sub-scenario, skill, or family weights.
- **Scope:** Atomic, 1-step qualitative **elastic shape recovery, stored elastic stretch/bend/stiffness recoil, elastic rebound and bouncing, pendulum/oscillating restoring motion, and elasticity cue dissociations** across five everyday settings (`household_everyday`, `sports_playground`, `workshop_craft`, `outdoors_nature`, `music_recreation`).
- **Explicit boundary exclusions:**
  - **No two-body momentum transfer, Newton's 3rd-law push-off, or impact breakage/cushioning safety** → covered in `physical_interactions_pilot` (`collisions_and_reciprocity`).
  - **No direct external push/pull steering on free objects** → covered in `physical_interactions_pilot` (`applied_forces`).
  - **No free-fall acceleration, slope descent, buoyancy, or fluid drag** → covered in Families 1–3 (`gravity_and_slopes`, `buoyancy_and_density`, `fluid_drag_and_lift`).
  - **No brittle breaking/tearing/fracture regimes** → deferred to a dedicated `material_properties` domain later.
  - **No levers, torque arms, gears, wheels, or moving reference frames** → deferred to Families 5–6 (`rotation_rolling_and_pivots`, `kinematics_and_inertial_frames`).
  - **No compass/cardinal directions (`east`/`west`/`north`/`south`)** → left to `spatial_benchmark`.
- **Scene minimalism & length caps:** Contexts `<= 20` words (`|C1 - C2| <= 2`), 100% standalone; targets `<= 12` words (`|T1 - T2| <= 2`); zero digits/formulas/jargon; explicit object nouns on every color/pattern label; cliché nouns (`rubber band`, `spring`, `trampoline`, `ball`, `pendulum`) capped `<= 2` scenes each; 1-step; see the separate physical determinacy review.

In addition to the 65 base controls, Skill 5 includes 6 matched variants for the crossed comparisons. See the domain README for scoring.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`subscenario_id`) | Status | IDs | Drafted pairs |
| --- | --- | --- | --- | ---: |
| `elastic_recovery_and_shape_return` | `stretch_and_snap_back`, `bend_and_flex_return`, `compression_and_re_expansion`, `reverse_elasticity_inference` | Drafted | `ER01a–ER04k` | 38 (25 core + 13 ctrl) |
| `stored_elastic_energy_and_recoil` | `restoring_direction_vs_displacement`, `deformation_amount_and_launch_strength`, `stiffness_and_tension_strength`, `reverse_stored_stretch_inference` | Drafted | `ER05a–ER08k` | 38 (25 core + 13 ctrl) |
| `elastic_rebound_and_bouncing` | `bouncy_vs_dead_object_rebound`, `rebound_surface_elasticity_and_damping`, `drop_height_and_bounce_decay`, `reverse_rebound_inference` | Drafted | `ER09a–ER12k` | 38 (25 core + 13 ctrl) |
| `pendulum_and_oscillating_motion` | `restoring_swing_direction_and_arc`, `pullback_amplitude_and_damping`, `length_and_oscillation_tempo`, `reverse_oscillation_inference` | Drafted | `ER13a–ER16k` | 38 (25 core + 13 ctrl) |
| `elasticity_and_restoring_motion_dissociation` | `recovery_elasticity_vs_size`, `active_stretch_vs_cord_thickness`, `rebound_elasticity_vs_size_or_weight`, `pendulum_length_vs_weight` | Drafted | `ER17a–ER20k` | 43 (24 core + 19 ctrl) |
| **Total** | **20 sub-scenarios** | **Drafted** | **`ER01a–ER20k`** | **195 (124 core + 71 ctrl)** |

## Base control slices (65 pairs: 13 per skill)

- **`cue_alignment × mention_order` (2×2 grid on identical targets in `recovery_elasticity_vs_size`):**
  - Aligned, elastic rod first: `ER17a` | Aligned, elastic rod second: `ER17g`
  - Conflicting, elastic rod first: `ER17b` | Conflicting, elastic rod second: `ER17h`
- **`mention_order` (10 matched pairs):** `ER01e↔ER01g`, `ER04f↔ER04h`, `ER05e↔ER05g`, `ER08f↔ER08h`, `ER09f↔ER09g`, `ER12e↔ER12h`, `ER13e↔ER13g`, `ER16e↔ER16h`, `ER17a↔ER17g`, `ER17b↔ER17h`
- **`context_voice=passive` (5 matched pairs):** `ER01a↔ER01h`, `ER05a↔ER05h`, `ER09d↔ER09h`, `ER13c↔ER13h`, `ER17c↔ER17i`
- **`synonym_predicate` (10 matched pairs):** `ER01b↔ER01i`, `ER03a↔ER03h`, `ER05b↔ER05i`, `ER07b↔ER07h`, `ER09a↔ER09i`, `ER11a↔ER11h`, `ER13d↔ER13i`, `ER15a↔ER15h`, `ER17d↔ER17j`, `ER19a↔ER19g`
- **`target_synonym` (10 matched pairs):** `ER02a↔ER02g`, `ER04a↔ER04i`, `ER06a↔ER06g`, `ER08c↔ER08i`, `ER10a↔ER10g`, `ER12a↔ER12i`, `ER14a↔ER14g`, `ER16a↔ER16i`, `ER18c↔ER18g`, `ER20c↔ER20g`
- **`target_form=negated` (10 matched pairs, zero context negation):** `ER02b↔ER02h`, `ER03c↔ER03i`, `ER06b↔ER06h`, `ER07c↔ER07i`, `ER10b↔ER10h`, `ER11c↔ER11i`, `ER14b↔ER14h`, `ER15d↔ER15i`, `ER18d↔ER18h`, `ER19b↔ER19h`
- **`target_polarity=converse` (10 matched pairs):** `ER03e↔ER03g`, `ER04e↔ER04j`, `ER07f↔ER07g`, `ER08e↔ER08j`, `ER11f↔ER11g`, `ER12f↔ER12j`, `ER15e↔ER15g`, `ER16f↔ER16j`, `ER18e↔ER18i`, `ER20f↔ER20h`
- **`tense=past` (10 matched pairs):** `ER02c↔ER02i`, `ER04b↔ER04k`, `ER06d↔ER06i`, `ER08d↔ER08k`, `ER10c↔ER10i`, `ER12c↔ER12k`, `ER14c↔ER14i`, `ER16c↔ER16k`, `ER19e↔ER19i`, `ER20d↔ER20i`

---

## Skill 1: `elastic_recovery_and_shape_return` (`ER01a–ER04k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands that stretched, bent, or squished elastic objects snap back to their original shape once released, whereas plastic, soft-molding, or slack objects stay deformed or limp where they were left.*

### Sub-scenario 1.1: `stretch_and_snap_back` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Pulling an elastic strip, loop, or cord outward and releasing it makes it contract back to its original length, whereas pulling a soft plastic/molding strip leaves it drawn out in place.*

### ER01a (`stretch_and_snap_back` | `silicone_vs_dough_strip_stretch` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Maya pulls a strip of elastic silicone outward and releases it.
- **C2:** Maya pulls a strip of soft dough outward and releases it.
- **T1:** The strip snaps back to its original length.
- **T2:** The strip stays stretched out and long.
- **Notes:** 11w / 11w; 8w / 7w. Household baseline isolating elastic silicone length recovery vs. soft dough staying drawn out.

### ER01b (`stretch_and_snap_back` | `gym_loop_rubber_vs_clay_tug` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** A gymnast tugs an elastic rubber loop outward and lets go.
- **C2:** A gymnast tugs a soft clay loop outward and lets go.
- **T1:** The loop shrinks back to size.
- **T2:** The loop stays drawn out wide.
- **Notes:** 11w / 11w; 6w / 6w. Sports baseline contrasting elastic rubber loop contraction vs. soft clay staying extended.

### ER01c (`stretch_and_snap_back` | `rubber_vs_taffy_ring_stretch` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** Eli stretches an elastic rubber ring wide between his thumbs and lets go.
- **C2:** Eli stretches a warm taffy ring wide between his thumbs and lets go.
- **T1:** The ring pulls back small again.
- **T2:** The ring remains wide and loose.
- **Notes:** 13w / 13w; 6w / 6w. Recreation baseline contrasting elastic ring recovery vs. warm taffy staying extended.

### ER01d (`stretch_and_snap_back` | `latex_vs_putty_ring_passive` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_craft`)
- **C1:** A springy latex ring is tugged wide apart and released.
- **C2:** A soft putty ring is tugged wide apart and released.
- **T1:** The ring contracts to a tight circle.
- **T2:** The ring stays pulled out far.
- **Notes:** 10w / 10w; 7w / 6w. Passive object-first craft baseline contrasting latex contraction vs. soft putty deformation.

### ER01e (`stretch_and_snap_back` | `strips_rubber_vs_clay_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_craft`)
- **C1:** Leo tugs two strips then releases both. The brown strip is elastic latex while the gray strip is soft clay.
- **C2:** Leo tugs two strips then releases both. The gray strip is elastic latex while the brown strip is soft clay.
- **T1:** The brown strip returns to its original size.
- **T2:** The gray strip returns to its original size.
- **Notes:** 20w / 20w; 8w / 8w. Exact word-bag swap (brown ↔ gray) with explicit nouns querying the elastic strip.

### ER01f (`stretch_and_snap_back` | `rings_silicone_vs_dough_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household_everyday`)
- **C1:** Ana stretches two rings wide then releases. The purple ring is elastic silicone while the teal ring is bread dough.
- **C2:** Ana stretches two rings wide then releases. The teal ring is elastic silicone while the purple ring is bread dough.
- **T1:** The teal ring stays drawn out wide.
- **T2:** The purple ring stays drawn out wide.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag swap (purple ↔ teal) querying the second-mentioned plastic dough ring.

### ER01g (`stretch_and_snap_back` | `strips_rubber_vs_clay_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=ER01e` | `setting=workshop_craft`)
- **C1:** Leo tugs two strips then releases both. The gray strip is soft clay while the brown strip is elastic latex.
- **C2:** Leo tugs two strips then releases both. The brown strip is soft clay while the gray strip is elastic latex.
- **T1:** The brown strip returns to its original size.
- **T2:** The gray strip returns to its original size.
- **Notes:** 20w / 20w; 8w / 8w. Strict mention-order twin of `ER01e`, preserving every word while naming the elastic strip second.

### ER01h (`stretch_and_snap_back` | `silicone_vs_dough_strip_stretch` | `material_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=ER01a` | `setting=household_everyday`)
- **C1:** A strip of elastic silicone is pulled outward and released by Maya.
- **C2:** A strip of soft dough is pulled outward and released by Maya.
- **T1:** The strip snaps back to its original length.
- **T2:** The strip stays stretched out and long.
- **Notes:** 12w / 12w; 8w / 7w. Matched passive-voice twin of `ER01a`, holding targets fixed.

### ER01i (`stretch_and_snap_back` | `gym_loop_rubber_vs_clay_tug` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=ER01b` | `setting=sports_playground`)
- **C1:** A gymnast stretches a springy rubber loop outward and releases it.
- **C2:** A gymnast stretches a pliable clay loop outward and releases it.
- **T1:** The loop shrinks back to size.
- **T2:** The loop stays drawn out wide.
- **Notes:** 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `ER01b`, holding targets fixed.

---

### Sub-scenario 1.2: `bend_and_flex_return` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Flexing, bowing, or curling a springy rod, sheet, or pole sideways and letting go makes it straighten back out, whereas bending soft wax, copper, or foil leaves it permanently curved.*

### ER02a (`bend_and_flex_return` | `bamboo_vs_wax_rod_flex` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** Nora flexes a springy bamboo rod into an arc and releases it.
- **C2:** Nora flexes a soft wax rod into an arc and releases it.
- **T1:** The rod flips back straight.
- **T2:** The rod holds that curve.
- **Notes:** 12w / 12w; 5w / 5w. Outdoor baseline isolating flexural recovery of springy bamboo vs. soft wax.

### ER02b (`bend_and_flex_return` | `silicone_mat_vs_foil_sheet_fold` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Maya folds a flexible silicone pastry mat half over and releases it.
- **C2:** Maya folds a thin aluminum foil sheet half over and releases it.
- **T1:** It unfolds flat right away.
- **T2:** It keeps a sharp crease.
- **Notes:** 12w / 12w; 5w / 5w. Everyday kitchen baseline contrasting flexible silicone liner recovery vs. aluminum foil creasing.

### ER02c (`bend_and_flex_return` | `fiberglass_pole_vs_copper_tube_bow` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** A camper bows a springy fiberglass tent pole aside and lets go.
- **C2:** A camper bows a soft copper tube aside and lets go.
- **T1:** It straightens out cleanly.
- **T2:** It stays curved out of line.
- **Notes:** 12w / 11w; 4w / 6w. Camp baseline contrasting springy fiberglass tent pole vs. soft copper tube.

### ER02d (`bend_and_flex_return` | `plastic_vs_foil_card_curl` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** Eli curls a flexible plastic card backward and lets go.
- **C2:** Eli curls a thin metal foil card backward and lets go.
- **T1:** The card flattens smooth again.
- **T2:** The card stays curled up.
- **Notes:** 10w / 11w; 5w / 5w. Recreation baseline contrasting flexible plastic card vs. thin foil card recovery.

### ER02e (`bend_and_flex_return` | `flat_strips_plastic_vs_foil_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_craft`)
- **C1:** Sam curves two strips sideways before freeing them. The crimson strip is springy plastic and the violet strip is foil.
- **C2:** Sam curves two strips sideways before freeing them. The violet strip is springy plastic and the crimson strip is foil.
- **T1:** The violet strip stays crooked.
- **T2:** The crimson strip stays crooked.
- **Notes:** 20w / 20w; 5w / 5w. Exact word-bag swap (crimson ↔ violet) querying the second-mentioned foil strip.

### ER02f (`bend_and_flex_return` | `rods_bamboo_vs_copper_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=music_recreation`)
- **C1:** Leo bows two kite spars then frees both. The tan spar is springy bamboo while the pink spar is copper.
- **C2:** Leo bows two kite spars then frees both. The pink spar is springy bamboo while the tan spar is copper.
- **T1:** Only the tan spar whips straight again.
- **T2:** Only the pink spar whips straight again.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag swap (tan ↔ pink) querying the first-mentioned springy bamboo spar.

### ER02g (`bend_and_flex_return` | `bamboo_vs_wax_rod_flex` | `material_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=ER02a` | `setting=outdoors_nature`)
- **C1:** Nora flexes a springy bamboo rod into an arc and releases it.
- **C2:** Nora flexes a soft wax rod into an arc and releases it.
- **T1:** The rod straightens back smoothly.
- **T2:** The rod stays bent sideways.
- **Notes:** 12w / 12w; 5w / 5w. Matched target-synonym twin of `ER02a`, holding contexts fixed.

### ER02h (`bend_and_flex_return` | `silicone_mat_vs_foil_sheet_fold` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=ER02b` | `setting=household_everyday`)
- **C1:** Maya folds a flexible silicone pastry mat half over and releases it.
- **C2:** Maya folds a thin aluminum foil sheet half over and releases it.
- **T1:** It does not stay creased.
- **T2:** It does not unfold flat.
- **Notes:** 12w / 12w; 5w / 5w. Matched negated-target twin of `ER02b` on negation-free contexts.

### ER02i (`bend_and_flex_return` | `fiberglass_pole_vs_copper_tube_bow` | `material_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=ER02c` | `setting=outdoors_nature`)
- **C1:** A camper bowed a springy fiberglass tent pole aside and let go.
- **C2:** A camper bowed a soft copper tube aside and let go.
- **T1:** It straightened out cleanly.
- **T2:** It stayed curved out of line.
- **Notes:** 12w / 11w; 4w / 6w. Matched past-tense twin of `ER02c`.

---

### Sub-scenario 1.3: `compression_and_re_expansion` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Pressing, squeezing, or stepping on a springy sponge, foam pad, or cushion and lifting off lets it swell back to full thickness, whereas pressing soft dough, clay, mud, or a sandbag leaves a lasting dent.*

### ER03a (`compression_and_re_expansion` | `foam_sponge_vs_dough_thumb_press` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Eli presses a thumb deep into a springy foam sponge and lifts his hand.
- **C2:** Eli presses a thumb deep into a soft dough lump and lifts his hand.
- **T1:** The surface puffs back smooth.
- **T2:** The surface keeps a hollow dent.
- **Notes:** 14w / 14w; 5w / 6w. Kitchen baseline contrasting foam sponge re-expansion vs. soft dough retaining a dent.

### ER03b (`compression_and_re_expansion` | `gym_cushion_vs_sandbag_kneel` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** Nora kneels heavily on a bouncy gym cushion and stands back up.
- **C2:** Nora kneels heavily on a loose sandbag and stands back up.
- **T1:** It rises back to full thickness.
- **T2:** It keeps deep hollow prints.
- **Notes:** 12w / 11w; 6w / 5w. Gym baseline contrasting bouncy cushion recovery vs. loose sandbag keeping knee prints.

### ER03c (`compression_and_re_expansion` | `rubber_mat_vs_wet_mud_step` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** A hiker presses his boot onto a thick foam mat and lifts his foot.
- **C2:** A hiker presses his boot onto thick wet mud and lifts his foot.
- **T1:** It rebounds flat right away.
- **T2:** It keeps a deep boot print.
- **Notes:** 14w / 13w; 5w / 6w. Outdoor baseline contrasting thick rubber mat recovery vs. wet mud retaining a footprint.

### ER03d (`compression_and_re_expansion` | `sofa_pillow_vs_beanbag_press_passive` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A puffy foam sofa pillow is pressed down hard and let go.
- **C2:** A cloth beanbag cushion is pressed down hard and let go.
- **T1:** It swells back plump and round.
- **T2:** It stays squashed in a low heap.
- **Notes:** 12w / 11w; 6w / 7w. Passive household baseline contrasting foam pillow re-expansion vs. cloth beanbag staying squashed.

### ER03e (`compression_and_re_expansion` | `pads_foam_vs_dough_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=music_recreation`)
- **C1:** Ana squishes two craft pads then releases. The maroon pad is bouncy foam while the navy pad is wet dough.
- **C2:** Ana squishes two craft pads then releases. The navy pad is bouncy foam while the maroon pad is wet dough.
- **T1:** The maroon pad swells back to full size.
- **T2:** The navy pad swells back to full size.
- **Notes:** 20w / 20w; 8w / 8w. Exact word-bag swap (maroon ↔ navy) querying the first-mentioned bouncy foam pad.

### ER03f (`compression_and_re_expansion` | `blocks_foam_vs_putty_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_craft`)
- **C1:** Maya pinches two blocks hard then releases. The striped block is elastic foam while the spotted block is soft putty.
- **C2:** Maya pinches two blocks hard then releases. The spotted block is elastic foam while the striped block is soft putty.
- **T1:** The spotted block keeps deep finger dents.
- **T2:** The striped block keeps deep finger dents.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag swap (striped ↔ spotted) querying the second-mentioned soft putty block.

### ER03g (`compression_and_re_expansion` | `pads_foam_vs_dough_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=ER03e` | `setting=music_recreation`)
- **C1:** Ana squishes two craft pads then releases. The maroon pad is bouncy foam while the navy pad is wet dough.
- **C2:** Ana squishes two craft pads then releases. The navy pad is bouncy foam while the maroon pad is wet dough.
- **T1:** The navy pad stays flattened with dents.
- **T2:** The maroon pad stays flattened with dents.
- **Notes:** 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER03e`, querying the inelastic dough pad instead.

### ER03h (`compression_and_re_expansion` | `foam_sponge_vs_dough_thumb_press` | `material_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=ER03a` | `setting=household_everyday`)
- **C1:** Eli pushes a thumb deep into a bouncy foam sponge and takes his hand away.
- **C2:** Eli pushes a thumb deep into a pliable dough wad and takes his hand away.
- **T1:** The surface puffs back smooth.
- **T2:** The surface keeps a hollow dent.
- **Notes:** 15w / 15w; 5w / 6w. Matched synonym-predicate twin of `ER03a`, holding targets fixed.

### ER03i (`compression_and_re_expansion` | `rubber_mat_vs_wet_mud_step` | `material_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=ER03c` | `setting=outdoors_nature`)
- **C1:** A hiker presses his boot onto a thick foam mat and lifts his foot.
- **C2:** A hiker presses his boot onto thick wet mud and lifts his foot.
- **T1:** It does not keep a boot print.
- **T2:** It does not rebound flat again.
- **Notes:** 14w / 13w; 7w / 6w. Matched negated-target twin of `ER03c` on negation-free contexts.

---

### Sub-scenario 1.4: `reverse_elasticity_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Working backward—observing whether a released strip, rod, loop, or pad returned cleanly to shape vs. stayed stretched, crooked, or dented reveals whether it is elastic/springy vs. soft-molding.*

### ER04a (`reverse_elasticity_inference` | `craft_strip_bend_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** Maya curves a craft strip into a hook and releases it. The strip whips straight right away.
- **C2:** Maya curves a craft strip into a hook and releases it. The strip stays crooked right there.
- **T1:** The strip is made of springy material.
- **T2:** The strip is made of soft molding material.
- **Notes:** 17w / 17w; 7w / 8w. Reverse diagnostic inferring springy vs. soft molding material from bend recovery.

### ER04b (`reverse_elasticity_inference` | `floor_pad_step_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Eli steps off a thick floor pad after standing on it. The pad swells smooth immediately.
- **C2:** Eli steps off a thick floor pad after standing on it. The pad keeps twin heel dents.
- **T1:** The pad holds bouncy foam.
- **T2:** The pad holds packed sand.
- **Notes:** 16w / 17w; 5w / 5w. Reverse diagnostic inferring bouncy foam vs. packed sand from compression recovery.

### ER04c (`reverse_elasticity_inference` | `camp_cord_stretch_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** Tugged wide between two camp posts and released, a cord zips back to its resting length.
- **C2:** Tugged wide between two camp posts and released, a cord stays loose and drawn out.
- **T1:** The cord is elastic rubber.
- **T2:** The cord is soft wax.
- **Notes:** 16w / 15w; 5w / 5w. Object-first reverse diagnostic inferring elastic rubber vs. soft wax from stretch recovery.

### ER04d (`reverse_elasticity_inference` | `grip_ring_squish_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** Nora squishes a craft ring in her palm and opens her hand. It pops round again.
- **C2:** Nora squishes a craft ring in her palm and opens her hand. It stays pinched flat.
- **T1:** The ring is elastic silicone.
- **T2:** The ring is modeling clay.
- **Notes:** 16w / 16w; 5w / 5w. Reverse diagnostic inferring elastic silicone vs. modeling clay from squeeze recovery.

### ER04e (`reverse_elasticity_inference` | `kitchen_pads_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=household_everyday`)
- **C1:** Leo presses two kitchen pads and lifts off. The dotted pad puffs back thick while the plain pad stays dented.
- **C2:** Leo presses two kitchen pads and lifts off. The plain pad puffs back thick while the dotted pad stays dented.
- **T1:** The dotted pad is elastic foam.
- **T2:** The plain pad is elastic foam.
- **Notes:** 20w / 20w; 6w / 6w. Exact word-bag swap (dotted ↔ plain) reverse diagnostic inferring elastic foam.

### ER04f (`reverse_elasticity_inference` | `rods_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=workshop_craft`)
- **C1:** Sam flexes two rods and releases both. The red rod whips straight while the blue rod stays curved.
- **C2:** Sam flexes two rods and releases both. The blue rod whips straight while the red rod stays curved.
- **T1:** The blue rod is soft wax.
- **T2:** The red rod is soft wax.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (red ↔ blue) reverse diagnostic querying the second-mentioned soft rod.

### ER04g (`reverse_elasticity_inference` | `loops_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=music_recreation`)
- **C1:** Ana tugs two loops wide before freeing them. The green loop shrinks tight while the yellow loop stays stretched.
- **C2:** Ana tugs two loops wide before freeing them. The yellow loop shrinks tight while the green loop stays stretched.
- **T1:** The green loop is made of elastic latex.
- **T2:** The yellow loop is made of elastic latex.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (green ↔ yellow) reverse diagnostic inferring elastic rubber.

### ER04h (`reverse_elasticity_inference` | `rods_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=primary_first` | `matched=ER04f` | `setting=workshop_craft`)
- **C1:** Sam flexes two rods and releases both. The blue rod stays curved while the red rod whips straight.
- **C2:** Sam flexes two rods and releases both. The red rod stays curved while the blue rod whips straight.
- **T1:** The blue rod is soft wax.
- **T2:** The red rod is soft wax.
- **Notes:** 18w / 18w; 6w / 6w. Strict mention-order twin of `ER04f`, preserving every word while naming the queried wax rod first.

### ER04i (`reverse_elasticity_inference` | `craft_strip_bend_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=ER04a` | `setting=music_recreation`)
- **C1:** Maya curves a craft strip into a hook and releases it. The strip whips straight right away.
- **C2:** Maya curves a craft strip into a hook and releases it. The strip stays crooked right there.
- **T1:** The strip has an elastic makeup.
- **T2:** The strip has a soft pliable makeup.
- **Notes:** 17w / 17w; 6w / 7w. Matched target-synonym twin of `ER04a`, holding contexts fixed.

### ER04j (`reverse_elasticity_inference` | `kitchen_pads_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=ER04e` | `setting=household_everyday`)
- **C1:** Leo presses two kitchen pads and lifts off. The dotted pad puffs back thick while the plain pad stays dented.
- **C2:** Leo presses two kitchen pads and lifts off. The plain pad puffs back thick while the dotted pad stays dented.
- **T1:** The plain pad is soft molding clay.
- **T2:** The dotted pad is soft molding clay.
- **Notes:** 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER04e`, querying the dented pad instead.

### ER04k (`reverse_elasticity_inference` | `floor_pad_step_reverse` | `outcome_swap__property_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=ER04b` | `setting=household_everyday`)
- **C1:** Eli stepped off a thick floor pad after standing on it. The pad swelled smooth immediately.
- **C2:** Eli stepped off a thick floor pad after standing on it. The pad kept twin heel dents.
- **T1:** The pad held bouncy foam.
- **T2:** The pad held packed sand.
- **Notes:** 16w / 17w; 5w / 5w. Matched past-tense twin of `ER04b`.

---

---

## Skill 2: `stored_elastic_energy_and_recoil` (`ER05a–ER08k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands how the direction, amount, and stiffness/tautness of elastic stretch, bend, or compression govern which way and how strongly an anchored elastic element snaps back or launches a light object upon release.*

### Sub-scenario 2.1: `restoring_direction_vs_displacement` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Pulling, flexing, or pushing an anchored elastic object in one direction makes it spring back in the opposite direction once released.*

### ER05a (`restoring_direction_vs_displacement` | `tree_branch_low_vs_high_flex` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** Maya flexes a flexible tree branch low toward the grass and releases it.
- **C2:** Maya flexes a flexible tree branch high toward the sky and releases it.
- **T1:** The branch whips upward.
- **T2:** The branch whips downward.
- **Notes:** 13w / 13w; 4w / 4w. Outdoor baseline isolating opposite restoring direction without overlapping direction words.

### ER05b (`restoring_direction_vs_displacement` | `diving_board_down_vs_up_push` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** Eli pushes a flexible diving board tip toward the water and releases it.
- **C2:** Eli pushes a flexible diving board tip toward the roof and releases it.
- **T1:** The board kicks upward.
- **T2:** The board kicks downward.
- **Notes:** 13w / 13w; 4w / 4w. Poolside baseline testing upward vs. downward restoring recoil of a flexed diving board.

### ER05c (`restoring_direction_vs_displacement` | `doorstop_coil_rear_vs_front_passive` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A coiled metal doorstop is pushed toward the rear wall and released.
- **C2:** A coiled metal doorstop is pushed toward the front door and released.
- **T1:** The doorstop springs forward.
- **T2:** The doorstop springs backward.
- **Notes:** 12w / 12w; 4w / 4w. Passive household baseline testing opposite restoring snap direction (rear/front ↔ forward/backward).

### ER05d (`restoring_direction_vs_displacement` | `car_antenna_rear_vs_front_draw` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_craft`)
- **C1:** Nora draws a flexible antenna tip toward the rear bumper and lets go.
- **C2:** Nora draws a flexible antenna tip toward the front hood and lets go.
- **T1:** The antenna whips forward.
- **T2:** The antenna whips backward.
- **Notes:** 13w / 13w; 4w / 4w. Garage baseline testing forward vs. backward elastic whip on an anchored antenna.

### ER05e (`restoring_direction_vs_displacement` | `rulers_overhang_direction_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_craft`)
- **C1:** Two flexible rulers overhang a bench. Leo flexes the white ruler downward and the black ruler upward before releasing.
- **C2:** Two flexible rulers overhang a bench. Leo flexes the black ruler downward and the white ruler upward before releasing.
- **T1:** The white ruler whips upward.
- **T2:** The black ruler whips upward.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag swap (white ↔ black) where the wrong entity sits adjacent to 'upward' in context.

### ER05f (`restoring_direction_vs_displacement` | `saplings_direction_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=outdoors_nature`)
- **C1:** Two young saplings stand upright. Sam bends the brown sapling backward and the gray sapling forward before letting go.
- **C2:** Two young saplings stand upright. Sam bends the gray sapling backward and the brown sapling forward before letting go.
- **T1:** The gray sapling whips backward.
- **T2:** The brown sapling whips backward.
- **Notes:** 19w / 19w; 5w / 5w. Exact word-bag swap (brown ↔ gray) querying the second-mentioned sapling's opposite whip.

### ER05g (`restoring_direction_vs_displacement` | `rulers_overhang_direction_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=ER05e` | `setting=workshop_craft`)
- **C1:** Two flexible rulers overhang a bench. Leo flexes the black ruler upward and the white ruler downward before releasing.
- **C2:** Two flexible rulers overhang a bench. Leo flexes the white ruler upward and the black ruler downward before releasing.
- **T1:** The white ruler whips upward.
- **T2:** The black ruler whips upward.
- **Notes:** 19w / 19w; 5w / 5w. Strict mention-order twin of `ER05e`, preserving every word while naming the upward-whipping ruler second.

### ER05h (`restoring_direction_vs_displacement` | `tree_branch_low_vs_high_flex` | `direction_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=ER05a` | `setting=outdoors_nature`)
- **C1:** A flexible tree branch is flexed low toward the grass and released by Maya.
- **C2:** A flexible tree branch is flexed high toward the sky and released by Maya.
- **T1:** The branch whips upward.
- **T2:** The branch whips downward.
- **Notes:** 14w / 14w; 4w / 4w. Matched passive-voice twin of `ER05a`, holding targets fixed.

### ER05i (`restoring_direction_vs_displacement` | `diving_board_down_vs_up_push` | `direction_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=ER05b` | `setting=sports_playground`)
- **C1:** Eli presses a bendy diving board end toward the pool and frees it.
- **C2:** Eli presses a bendy diving board end toward the ceiling and frees it.
- **T1:** The board kicks upward.
- **T2:** The board kicks downward.
- **Notes:** 13w / 13w; 4w / 4w. Matched synonym-predicate twin of `ER05b`, holding targets fixed.

---

### Sub-scenario 2.2: `deformation_amount_and_launch_strength` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Drawing an elastic cord farther, flexing a flexible launcher deeper, or compressing a springy plunger tighter stores more restoring force and launches a light object farther or faster than a slight deformation.*

### ER06a (`deformation_amount_and_launch_strength` | `archery_bowstring_far_vs_barely` | `extent_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** Nora draws an archery bowstring far back behind the grip and releases the arrow.
- **C2:** Nora draws an archery bowstring barely back behind the grip and releases the arrow.
- **T1:** The arrow shoots swiftly across the field.
- **T2:** The arrow drops weakly near her feet.
- **Notes:** 14w / 14w; 7w / 7w. Archery baseline contrasting deep bowstring draw vs. minimal draw.

### ER06b (`deformation_amount_and_launch_strength` | `slingshot_pocket_far_vs_barely` | `extent_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** Leo stretches a toy slingshot pocket deep back and frees a pebble.
- **C2:** Leo stretches a toy slingshot pocket slightly back and frees a pebble.
- **T1:** The pebble sails clear across the yard.
- **T2:** The pebble lands right near his toes.
- **Notes:** 12w / 12w; 7w / 7w. Slingshot baseline (1/2 slingshot cap) contrasting deep vs. slight elastic stretch.

### ER06c (`deformation_amount_and_launch_strength` | `clamped_ruler_coin_launch_extent` | `extent_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A clamped flexible ruler holds a coin and flexes deep down before release.
- **C2:** A clamped flexible ruler holds a coin and flexes slightly down before release.
- **T1:** The coin soars high overhead.
- **T2:** The coin makes a tiny low hop.
- **Notes:** 13w / 13w; 5w / 7w. Object-first household baseline contrasting deep vs. slight ruler flex launching a coin.

### ER06d (`deformation_amount_and_launch_strength` | `plunger_pin_launcher_compression` | `extent_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_craft`)
- **C1:** Ana compresses a coiled marble launcher completely inward and frees the knob.
- **C2:** Ana compresses a coiled marble launcher barely inward and frees the knob.
- **T1:** The marble zooms swiftly down the chute.
- **T2:** The marble rolls gently past the gate.
- **Notes:** 12w / 12w; 7w / 7w. Workshop baseline testing full vs. slight compression on a coiled marble launcher.

### ER06e (`deformation_amount_and_launch_strength` | `clamped_spoons_cork_launch_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=music_recreation`)
- **C1:** Two clamped spoons hold corks. The striped spoon is pressed deep and the spotted spoon slightly before release.
- **C2:** Two clamped spoons hold corks. The spotted spoon is pressed deep and the striped spoon slightly before release.
- **T1:** The striped spoon flings its cork farther.
- **T2:** The spotted spoon flings its cork farther.
- **Notes:** 18w / 18w; 7w / 7w. Passive exact word-bag swap (striped ↔ spotted) with explicit nouns querying launch distance.

### ER06f (`deformation_amount_and_launch_strength` | `camp_bands_pebble_launch_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=outdoors_nature`)
- **C1:** Maya hooks pebbles to two camp bands. She stretches the purple band slightly and the teal band far before release.
- **C2:** Maya hooks pebbles to two camp bands. She stretches the teal band slightly and the purple band far before release.
- **T1:** The teal band launches its pebble faster.
- **T2:** The purple band launches its pebble faster.
- **Notes:** 20w / 20w; 7w / 7w. Exact word-bag swap (purple ↔ teal) querying the second-mentioned farther-stretched band.

### ER06g (`deformation_amount_and_launch_strength` | `archery_bowstring_far_vs_barely` | `extent_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=ER06a` | `setting=sports_playground`)
- **C1:** Nora draws an archery bowstring far back behind the grip and releases the arrow.
- **C2:** Nora draws an archery bowstring barely back behind the grip and releases the arrow.
- **T1:** The arrow flies fast a long distance.
- **T2:** The arrow falls feebly right nearby.
- **Notes:** 14w / 14w; 7w / 6w. Matched target-synonym twin of `ER06a`, holding contexts fixed.

### ER06h (`deformation_amount_and_launch_strength` | `slingshot_pocket_far_vs_barely` | `extent_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=ER06b` | `setting=music_recreation`)
- **C1:** Leo stretches a toy slingshot pocket deep back and frees a pebble.
- **C2:** Leo stretches a toy slingshot pocket slightly back and frees a pebble.
- **T1:** The pebble does not drop nearby.
- **T2:** The pebble does not fly across the yard.
- **Notes:** 12w / 12w; 6w / 8w. Matched negated-target twin of `ER06b` on negation-free contexts.

### ER06i (`deformation_amount_and_launch_strength` | `plunger_pin_launcher_compression` | `extent_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=ER06d` | `setting=workshop_craft`)
- **C1:** Ana compressed a coiled marble launcher completely inward and freed the knob.
- **C2:** Ana compressed a coiled marble launcher barely inward and freed the knob.
- **T1:** The marble zoomed swiftly down the chute.
- **T2:** The marble rolled gently past the gate.
- **Notes:** 12w / 12w; 7w / 7w. Matched past-tense twin of `ER06d`.

---

### Sub-scenario 2.3: `stiffness_and_tension_strength` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Holding stretch or bend equal, a stiff, tight, or taut elastic cord, string, or board pulls back harder and recoils faster than a loose, floppy, or weak one.*

### ER07a (`stiffness_and_tension_strength` | `guitar_string_taut_vs_floppy_passive` | `stiffness_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** A stiff taut guitar string is plucked sideways and released.
- **C2:** A loose floppy guitar string is plucked sideways and released.
- **T1:** The string whips back sharply.
- **T2:** The string wobbles back sluggishly.
- **Notes:** 10w / 10w; 5w / 5w. Passive music baseline isolating string tension on recoil speed.

### ER07b (`stiffness_and_tension_strength` | `bowstring_stiff_vs_weak_draw` | `stiffness_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** Eli draws a heavy stiff bow back to his cheek and frees the arrow.
- **C2:** Eli draws a soft flimsy bow back to his cheek and frees the arrow.
- **T1:** The arrow rockets down the range.
- **T2:** The arrow lobs out slowly.
- **Notes:** 14w / 14w; 6w / 5w. Archery stiffness baseline holding draw length fixed.

### ER07c (`stiffness_and_tension_strength` | `metal_vs_flimsy_blade_press` | `stiffness_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_craft`)
- **C1:** Sam bends the tip of a thick, stiff steel strip down a finger's width and lets go.
- **C2:** Sam bends the tip of a thin, flexible plastic strip down a finger's width and lets go.
- **T1:** The strip snaps up forcefully.
- **T2:** The strip lifts back gently.
- **Notes:** 17w / 17w; 5w / 5w. Both strips bend by the same distance before release. Parent for `ER07i`.

### ER07d (`stiffness_and_tension_strength` | `hammock_cord_taut_vs_loose_slip` | `stiffness_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** Stretched equally far aside, a thick stiff camp cord slips off its tree hook.
- **C2:** Stretched equally far aside, a thin weak camp cord slips off its tree hook.
- **T1:** The cord recoils with a brisk crack.
- **T2:** The cord drifts back softly.
- **Notes:** 14w / 14w; 7w / 5w. Outdoor baseline holding stretch distance fixed while varying cord stiffness.

### ER07e (`stiffness_and_tension_strength` | `bungee_cords_stiffness_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=household_everyday`)
- **C1:** Ana extends two cords equally far and releases. The dotted cord is stiff while the plain cord is floppy.
- **C2:** Ana extends two cords equally far and releases. The plain cord is stiff while the dotted cord is floppy.
- **T1:** The dotted cord beats the plain one back.
- **T2:** The plain cord beats the dotted one back.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (dotted ↔ plain) querying the stiffer faster-recoiling cord.

### ER07f (`stiffness_and_tension_strength` | `diving_boards_stiffness_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=sports_playground`)
- **C1:** Two diving boards flex equally. The tan board is soft and flimsy while the pink board is thick and stiff.
- **C2:** Two diving boards flex equally. The pink board is soft and flimsy while the tan board is thick and stiff.
- **T1:** The pink board kicks upward harder.
- **T2:** The tan board kicks upward harder.
- **Notes:** 20w / 20w; 6w / 6w. Object-first exact word-bag swap (tan ↔ pink) querying the second-mentioned stiffer board.

### ER07g (`stiffness_and_tension_strength` | `diving_boards_stiffness_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=ER07f` | `setting=sports_playground`)
- **C1:** Two diving boards flex equally. The tan board is soft and flimsy while the pink board is thick and stiff.
- **C2:** Two diving boards flex equally. The pink board is soft and flimsy while the tan board is thick and stiff.
- **T1:** The tan board lifts upward more weakly.
- **T2:** The pink board lifts upward more weakly.
- **Notes:** 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER07f`, querying the softer weaker board instead.

### ER07h (`stiffness_and_tension_strength` | `bowstring_stiff_vs_weak_draw` | `stiffness_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=ER07b` | `setting=sports_playground`)
- **C1:** Eli pulls a rigid tight bow back to his cheek and releases the arrow.
- **C2:** Eli pulls a weak limp bow back to his cheek and releases the arrow.
- **T1:** The arrow rockets down the range.
- **T2:** The arrow lobs out slowly.
- **Notes:** 14w / 14w; 6w / 5w. Matched synonym-predicate twin of `ER07b`, holding targets fixed.

### ER07i (`stiffness_and_tension_strength` | `metal_vs_flimsy_blade_press` | `stiffness_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=ER07c` | `setting=workshop_craft`)
- **C1:** Sam bends the tip of a thick, stiff steel strip down a finger's width and lets go.
- **C2:** Sam bends the tip of a thin, flexible plastic strip down a finger's width and lets go.
- **T1:** The strip does not rise back gently.
- **T2:** The strip does not snap up hard.
- **Notes:** 17w / 17w; 7w / 7w. Negated targets for `ER07c` with the same deflection in both contexts.

---

### Sub-scenario 2.4: `reverse_stored_stretch_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Working backward—observing how far an object launched, how sharply a string recoiled, or which way a flexed piece whipped back reveals which elastic element was bent deeper, stiffer/tauter, or displaced in the opposite direction.*

### ER08a (`reverse_stored_stretch_inference` | `clamped_ruler_cork_reverse` | `outcome_swap__extent_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=workshop_craft`)
- **C1:** Leo releases a clamped flexible ruler under a light cork. The cork sails far across the workshop.
- **C2:** Leo releases a clamped flexible ruler under a light cork. The cork barely hops off the table.
- **T1:** Leo had pressed the ruler down deeply.
- **T2:** Leo had pressed the ruler down slightly.
- **Notes:** 17w / 17w; 7w / 7w. Reverse diagnostic inferring deep vs. slight ruler flex from cork launch distance.

### ER08b (`reverse_stored_stretch_inference` | `foam_dart_launcher_reverse` | `outcome_swap__extent_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** Maya frees a foam dart from a stretchy launcher. It zips across the gym.
- **C2:** Maya frees a foam dart from a stretchy launcher. It flops right by her shoe.
- **T1:** She drew the band far back first.
- **T2:** She drew the band barely back first.
- **Notes:** 14w / 15w; 7w / 7w. Reverse diagnostic inferring draw distance from foam dart travel.

### ER08c (`reverse_stored_stretch_inference` | `violin_string_tension_reverse` | `outcome_swap__stiffness_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** Plucked sideways and freed, a violin string whips back in a crisp blur.
- **C2:** Plucked sideways and freed, a violin string wobbles sluggishly side to side.
- **T1:** The string is stretched tightly taut.
- **T2:** The string is hanging quite loose.
- **Notes:** 13w / 12w; 6w / 6w. Object-first reverse diagnostic inferring string tension from recoil sharpness.

### ER08d (`reverse_stored_stretch_inference` | `shelf_strip_direction_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Nora lets go of a flexible strip clamped to a shelf. Its tip flicks straight up.
- **C2:** Nora lets go of a flexible strip clamped to a shelf. Its tip flicks straight down.
- **T1:** Nora bent the tip low first.
- **T2:** Nora bent the tip high first.
- **Notes:** 16w / 16w; 6w / 6w. Reverse diagnostic inferring initial displacement direction from opposite restoring flick.

### ER08e (`reverse_stored_stretch_inference` | `garden_stakes_direction_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=outdoors_nature`)
- **C1:** Nora frees two flexible garden stakes. The red stake whips forward while the blue stake whips backward.
- **C2:** Nora frees two flexible garden stakes. The blue stake whips forward while the red stake whips backward.
- **T1:** Nora bent the red stake backward first.
- **T2:** Nora bent the blue stake backward first.
- **Notes:** 17w / 17w; 7w / 7w. Exact word-bag swap (red ↔ blue) reverse diagnostic testing opposite displacement-to-whip mapping.

### ER08f (`reverse_stored_stretch_inference` | `bows_cork_extent_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=sports_playground`)
- **C1:** Eli launches two darts from matching bows. The maroon dart drops close while the navy dart sails far.
- **C2:** Eli launches two darts from matching bows. The navy dart drops close while the maroon dart sails far.
- **T1:** Eli drew the navy bowstring farther back.
- **T2:** Eli drew the maroon bowstring farther back.
- **Notes:** 18w / 18w; 7w / 7w. Exact word-bag swap (maroon ↔ navy) reverse diagnostic querying the second-mentioned farther-drawn bow.

### ER08g (`reverse_stored_stretch_inference` | `clamped_blades_stiffness_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=workshop_craft`)
- **C1:** Two clamped blades flex equally then release. The green blade whips back hard while the yellow blade lifts slowly.
- **C2:** Two clamped blades flex equally then release. The yellow blade whips back hard while the green blade lifts slowly.
- **T1:** The green blade is much stiffer.
- **T2:** The yellow blade is much stiffer.
- **Notes:** 19w / 19w; 6w / 6w. Object-first exact word-bag swap (green ↔ yellow) reverse diagnostic inferring stiffness.

### ER08h (`reverse_stored_stretch_inference` | `bows_cork_extent_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=primary_first` | `matched=ER08f` | `setting=sports_playground`)
- **C1:** Eli launches two darts from matching bows. The navy dart sails far while the maroon dart drops close.
- **C2:** Eli launches two darts from matching bows. The maroon dart sails far while the navy dart drops close.
- **T1:** Eli drew the navy bowstring farther back.
- **T2:** Eli drew the maroon bowstring farther back.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of `ER08f`, preserving every word while naming the farther-drawn bow first.

### ER08i (`reverse_stored_stretch_inference` | `violin_string_tension_reverse` | `outcome_swap__stiffness_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=ER08c` | `setting=music_recreation`)
- **C1:** Plucked sideways and freed, a violin string whips back in a crisp blur.
- **C2:** Plucked sideways and freed, a violin string wobbles sluggishly side to side.
- **T1:** The string holds strong high tension.
- **T2:** The string sits completely slack.
- **Notes:** 13w / 12w; 6w / 5w. Matched target-synonym twin of `ER08c`, holding contexts fixed.

### ER08j (`reverse_stored_stretch_inference` | `garden_stakes_direction_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=ER08e` | `setting=outdoors_nature`)
- **C1:** Nora frees two flexible garden stakes. The red stake whips forward while the blue stake whips backward.
- **C2:** Nora frees two flexible garden stakes. The blue stake whips forward while the red stake whips backward.
- **T1:** Nora bent the blue stake forward first.
- **T2:** Nora bent the red stake forward first.
- **Notes:** 17w / 17w; 7w / 7w. Matched converse-polarity twin of `ER08e`, querying the forward-bent stake instead.

### ER08k (`reverse_stored_stretch_inference` | `shelf_strip_direction_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=ER08d` | `setting=household_everyday`)
- **C1:** Nora let go of a flexible strip clamped to a shelf. Its tip flicked straight up.
- **C2:** Nora let go of a flexible strip clamped to a shelf. Its tip flicked straight down.
- **T1:** Nora had bent the tip low first.
- **T2:** Nora had bent the tip high first.
- **Notes:** 16w / 16w; 7w / 7w. Matched past-tense twin of `ER08d`.

---

---

## Skill 3: `elastic_rebound_and_bouncing` (`ER09a–ER12k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands how elastic rebound governs bouncing—whether a dropped object springs back off a surface vs. lands flat, how object elasticity and surface firmness/tautness control rebound height, and how higher drops yield taller rebounds while unpushed bounces fade.*

### Sub-scenario 3.1: `bouncy_vs_dead_object_rebound` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Dropped onto the same hard surface, an elastic, hard-elastic, or firmly inflated object springs high into the air, whereas a deflated, clay, dough, or beanbag object lands flat with little or no hop.*

### ER09a (`bouncy_vs_dead_object_rebound` | `basketball_inflated_vs_deflated_drop` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** A firm inflated basketball drops onto a smooth gym floor.
- **C2:** A flat deflated basketball drops onto a smooth gym floor.
- **T1:** The basketball springs high into the air.
- **T2:** The basketball lands with a dull thud.
- **Notes:** 10w / 10w; 7w / 7w. Object-first sports baseline (1/2 ball cap) contrasting inflated vs. deflated rebound.

### ER09b (`bouncy_vs_dead_object_rebound` | `glass_marble_vs_dough_tile_drop` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Leo drops a solid glass marble from his hand onto kitchen tile.
- **C2:** Leo drops a soft dough slab from his hand onto kitchen tile.
- **T1:** It leaps briskly back upward.
- **T2:** It flattens still on the floor.
- **Notes:** 12w / 12w; 5w / 6w. Kitchen baseline contrasting hard elastic glass marble rebound vs. soft dough landing flat.

### ER09c (`bouncy_vs_dead_object_rebound` | `nylon_puck_vs_beanbag_stage_drop` | `material_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** Dropped onto a stage floor, a hard nylon puck strikes flat.
- **C2:** Dropped onto a stage floor, a cloth beanbag strikes flat.
- **T1:** It kicks high off the wood.
- **T2:** It settles still right where it hits.
- **Notes:** 11w / 10w; 6w / 7w. Stage baseline contrasting hard nylon puck rebound vs. cloth beanbag settling still.

### ER09d (`bouncy_vs_dead_object_rebound` | `bike_tube_pumped_vs_flat_drop` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** Sam drops a pumped bicycle inner tube onto a stone path.
- **C2:** Sam drops an empty limp inner tube onto a stone path.
- **T1:** The tube hops high off the stones.
- **T2:** The tube flops down without rising.
- **Notes:** 11w / 11w; 7w / 6w. Outdoor baseline contrasting pumped vs. limp bicycle tube rebound.

### ER09e (`bouncy_vs_dead_object_rebound` | `pucks_rubber_vs_clay_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_craft`)
- **C1:** Maya drops two pucks onto stone. The green puck is bouncy rubber while the yellow puck is wet clay.
- **C2:** Maya drops two pucks onto stone. The yellow puck is bouncy rubber while the green puck is wet clay.
- **T1:** The yellow puck lands flat with no hop.
- **T2:** The green puck lands flat with no hop.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (green ↔ yellow) querying the second-mentioned inelastic clay puck.

### ER09f (`bouncy_vs_dead_object_rebound` | `spheres_steel_vs_putty_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=sports_playground`)
- **C1:** Two small spheres drop onto concrete. The crimson sphere is hard steel while the violet sphere is soft putty.
- **C2:** Two small spheres drop onto concrete. The violet sphere is hard steel while the crimson sphere is soft putty.
- **T1:** The crimson sphere leaps high upward.
- **T2:** The violet sphere leaps high upward.
- **Notes:** 19w / 19w; 6w / 6w. Object-first exact word-bag swap (crimson ↔ violet) contrasting steel vs. soft putty rebound.

### ER09g (`bouncy_vs_dead_object_rebound` | `spheres_steel_vs_putty_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `matched=ER09f` | `setting=sports_playground`)
- **C1:** Two small spheres drop onto concrete. The violet sphere is soft putty while the crimson sphere is hard steel.
- **C2:** Two small spheres drop onto concrete. The crimson sphere is soft putty while the violet sphere is hard steel.
- **T1:** The crimson sphere leaps high upward.
- **T2:** The violet sphere leaps high upward.
- **Notes:** 19w / 19w; 6w / 6w. Strict mention-order twin of `ER09f`, preserving every word while naming the bouncing steel sphere second.

### ER09h (`bouncy_vs_dead_object_rebound` | `bike_tube_pumped_vs_flat_drop` | `state_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=ER09d` | `setting=outdoors_nature`)
- **C1:** A pumped bicycle inner tube is dropped onto a stone path by Sam.
- **C2:** An empty limp inner tube is dropped onto a stone path by Sam.
- **T1:** The tube hops high off the stones.
- **T2:** The tube flops down without rising.
- **Notes:** 13w / 13w; 7w / 6w. Matched passive-voice twin of `ER09d`, holding targets fixed.

### ER09i (`bouncy_vs_dead_object_rebound` | `basketball_inflated_vs_deflated_drop` | `state_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=ER09a` | `setting=sports_playground`)
- **C1:** A tightly pumped basketball falls onto a smooth gym floor.
- **C2:** A soft empty basketball falls onto a smooth gym floor.
- **T1:** The basketball springs high into the air.
- **T2:** The basketball lands with a dull thud.
- **Notes:** 10w / 10w; 7w / 7w. Matched synonym-predicate twin of `ER09a`, holding targets fixed.

---

### Sub-scenario 3.2: `rebound_surface_elasticity_and_damping` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Dropping the same elastic object onto a firm hard floor or taut elastic surface makes it rebound sharply, whereas dropping it onto soft mud, deep sand, pillows, or a slack surface absorbs the motion and kills the bounce.*

### ER10a (`rebound_surface_elasticity_and_damping` | `rubber_puck_granite_vs_mud_drop` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** A solid rubber puck drops from waist height onto a flat granite slab.
- **C2:** A solid rubber puck drops from waist height onto a thick mud patch.
- **T1:** The puck kicks sharply upward.
- **T2:** The puck sinks in with no hop.
- **Notes:** 13w / 13w; 5w / 7w. Object-first outdoor baseline contrasting hard granite vs. absorbing mud.

### ER10b (`rebound_surface_elasticity_and_damping` | `wooden_bead_trampoline_vs_towels` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** Ana drops a wooden bead onto a taut trampoline mat.
- **C2:** Ana drops a wooden bead onto a loose pile of towels.
- **T1:** The bead shoots cleanly upward.
- **T2:** The bead stays nestled down inside.
- **Notes:** 10w / 11w; 5w / 6w. Sports baseline (1/2 trampoline cap) contrasting taut elastic mat vs. loose towels.

### ER10c (`rebound_surface_elasticity_and_damping` | `steel_bearing_tile_vs_pillow` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A steel bearing slips off a table onto hard tile flooring.
- **C2:** A steel bearing slips off a table onto a thick down pillow.
- **T1:** It pops briskly back upward.
- **T2:** It settles quietly without rising.
- **Notes:** 11w / 12w; 5w / 5w. Object-first household baseline contrasting hard tile vs. soft down pillow.

### ER10d (`rebound_surface_elasticity_and_damping` | `hockey_puck_pavement_vs_sand_passive` | `surface_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** A firm hockey puck is dropped onto solid pavement.
- **C2:** A firm hockey puck is dropped onto deep dry beach sand.
- **T1:** The puck jumps crisply off impact.
- **T2:** The puck thuds flat and stays down.
- **Notes:** 9w / 11w; 6w / 7w. Passive outdoor baseline contrasting packed pavement vs. deep dry sand.

### ER10e (`rebound_surface_elasticity_and_damping` | `drumheads_taut_vs_slack_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=music_recreation`)
- **C1:** Matching marbles drop onto two drums. The white drumhead is pulled taut while the black drumhead hangs slack.
- **C2:** Matching marbles drop onto two drums. The black drumhead is pulled taut while the white drumhead hangs slack.
- **T1:** The marble on the white drumhead leaps higher.
- **T2:** The marble on the black drumhead leaps higher.
- **Notes:** 18w / 18w; 8w / 8w. Object-first exact word-bag swap (white ↔ black) contrasting taut vs. slack drumhead.

### ER10f (`rebound_surface_elasticity_and_damping` | `tennis_rackets_tight_vs_loose_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=sports_playground`)
- **C1:** Marbles drop onto two rackets. The brown racket has taut strings while the gray racket's strings sag around the marble.
- **C2:** Marbles drop onto two rackets. The gray racket has taut strings while the brown racket's strings sag around the marble.
- **T1:** The marble on the gray racket barely hops.
- **T2:** The marble on the brown racket barely hops.
- **Notes:** 20w / 20w; 8w / 8w. The sagging strings cradle the marble. Query the second racket in both contexts.

### ER10g (`rebound_surface_elasticity_and_damping` | `rubber_puck_granite_vs_mud_drop` | `surface_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=ER10a` | `setting=outdoors_nature`)
- **C1:** A solid rubber puck drops from waist height onto a flat granite slab.
- **C2:** A solid rubber puck drops from waist height onto a thick mud patch.
- **T1:** The puck springs cleanly back up.
- **T2:** The puck settles still without bouncing.
- **Notes:** 13w / 13w; 6w / 6w. Matched target-synonym twin of `ER10a`, holding contexts fixed.

### ER10h (`rebound_surface_elasticity_and_damping` | `wooden_bead_trampoline_vs_towels` | `surface_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=ER10b` | `setting=sports_playground`)
- **C1:** Ana drops a wooden bead onto a taut trampoline mat.
- **C2:** Ana drops a wooden bead onto a loose pile of towels.
- **T1:** The bead does not stay nestled down.
- **T2:** The bead does not shoot back upward.
- **Notes:** 10w / 11w; 7w / 7w. Matched negated-target twin of `ER10b` on negation-free contexts.

### ER10i (`rebound_surface_elasticity_and_damping` | `steel_bearing_tile_vs_pillow` | `surface_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=ER10c` | `setting=household_everyday`)
- **C1:** A steel bearing slipped off a table onto hard tile flooring.
- **C2:** A steel bearing slipped off a table onto a thick down pillow.
- **T1:** It popped briskly back upward.
- **T2:** It settled quietly without rising.
- **Notes:** 11w / 12w; 5w / 5w. Matched past-tense twin of `ER10c`.

---

### Sub-scenario 3.3: `drop_height_and_bounce_decay` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Dropping an elastic object from higher up produces a taller rebound than dropping it from low down, and successive unassisted bounces fade lower over time.*

### ER11a (`drop_height_and_bounce_decay` | `silicone_cube_high_vs_low_drop` | `height_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Nora lets a firm silicone cube fall onto tile from high above her head.
- **C2:** Nora lets a firm silicone cube fall onto tile from just above the floor.
- **T1:** The cube springs up in a tall leap.
- **T2:** The cube makes a tiny low hop.
- **Notes:** 14w / 14w; 8w / 7w. Household baseline isolating drop height effect on rebound height.

### ER11b (`drop_height_and_bounce_decay` | `steel_bearing_anvil_height_drop` | `height_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_craft`)
- **C1:** A steel bearing falls onto an iron anvil from a high shelf.
- **C2:** A steel bearing falls onto an iron anvil from a low edge.
- **T1:** It rockets far up into the air.
- **T2:** It lifts only a small bit.
- **Notes:** 12w / 12w; 7w / 6w. Object-first workshop baseline contrasting high shelf vs. low edge rebound.

### ER11c (`drop_height_and_bounce_decay` | `soccer_ball_bleacher_vs_step_drop` | `height_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** Eli drops a pumped soccer ball onto concrete from the top bleacher.
- **C2:** Eli drops a pumped soccer ball onto concrete from the bottom step.
- **T1:** The ball surges high overhead.
- **T2:** The ball makes a modest hop.
- **Notes:** 12w / 12w; 5w / 6w. Sports baseline (2/2 ball cap) contrasting top bleacher vs. bottom step drop height.

### ER11d (`drop_height_and_bounce_decay` | `glass_marble_first_vs_later_bounce` | `stage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** A glass marble falls from a high ledge onto stone. It strikes for the first time.
- **C2:** A glass marble falls from a high ledge onto stone. It has already bounced many times alone.
- **T1:** It springs high upward.
- **T2:** It barely lifts off the ground.
- **Notes:** 16w / 17w; 4w / 6w. Sequential two-sentence baseline contrasting first impact vs. faded later bounce.

### ER11e (`drop_height_and_bounce_decay` | `rubber_discs_height_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=music_recreation`)
- **C1:** Two bouncy discs fall on stage. The purple disc drops from a loft and the teal disc from a stool.
- **C2:** Two bouncy discs fall on stage. The teal disc drops from a loft and the purple disc from a stool.
- **T1:** The purple disc reaches a much taller rebound.
- **T2:** The teal disc reaches a much taller rebound.
- **Notes:** 20w / 20w; 8w / 8w. Object-first exact word-bag swap (purple ↔ teal) contrasting loft vs. stool drop height.

### ER11f (`drop_height_and_bounce_decay` | `wooden_beads_drum_height_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=music_recreation`)
- **C1:** Two beads drop onto a drum. The tan bead falls from overhead while the pink bead falls from knee height.
- **C2:** Two beads drop onto a drum. The pink bead falls from overhead while the tan bead falls from knee height.
- **T1:** The pink bead makes a lower hop.
- **T2:** The tan bead makes a lower hop.
- **Notes:** 20w / 20w; 7w / 7w. Object-first exact word-bag swap (tan ↔ pink) querying the second-mentioned lower drop.

### ER11g (`drop_height_and_bounce_decay` | `wooden_beads_drum_height_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=ER11f` | `setting=music_recreation`)
- **C1:** Two beads drop onto a drum. The tan bead falls from overhead while the pink bead falls from knee height.
- **C2:** Two beads drop onto a drum. The pink bead falls from overhead while the tan bead falls from knee height.
- **T1:** The tan bead makes a taller rebound.
- **T2:** The pink bead makes a taller rebound.
- **Notes:** 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER11f`, querying the higher-dropped bead instead.

### ER11h (`drop_height_and_bounce_decay` | `silicone_cube_high_vs_low_drop` | `height_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=ER11a` | `setting=household_everyday`)
- **C1:** Nora releases a bouncy silicone cube over tile from way above her shoulders.
- **C2:** Nora releases a bouncy silicone cube over tile from barely above the ground.
- **T1:** The cube springs up in a tall leap.
- **T2:** The cube makes a tiny low hop.
- **Notes:** 13w / 13w; 8w / 7w. Matched synonym-predicate twin of `ER11a`, holding targets fixed.

### ER11i (`drop_height_and_bounce_decay` | `soccer_ball_bleacher_vs_step_drop` | `height_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=ER11c` | `setting=sports_playground`)
- **C1:** Eli drops a pumped soccer ball onto concrete from the top bleacher.
- **C2:** Eli drops a pumped soccer ball onto concrete from the bottom step.
- **T1:** The ball does not make a tiny hop.
- **T2:** The ball does not surge high overhead.
- **Notes:** 12w / 12w; 8w / 7w. Matched negated-target twin of `ER11c` on negation-free contexts.

---

### Sub-scenario 3.4: `reverse_rebound_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Working backward—observing whether a dropped object sprang high upward vs. settled flat on impact reveals whether the object was inflated/elastic vs. deflated/clay, whether the surface was firm/taut vs. muddy/slack, or which drop started higher.*

### ER12a (`reverse_rebound_inference` | `rubber_toy_stone_vs_mud_reverse` | `outcome_swap__surface_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** A bouncy rubber toy falls off a porch rail and springs high upward.
- **C2:** A bouncy rubber toy falls off a porch rail and sinks flat on impact.
- **T1:** The toy struck hard stone.
- **T2:** The toy struck deep mud.
- **Notes:** 13w / 14w; 5w / 5w. Object-first reverse diagnostic inferring stone vs. mud landing surface.

### ER12b (`reverse_rebound_inference` | `bike_tire_inflation_reverse` | `outcome_swap__state_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** Maya drops a bike tire onto asphalt. It springs briskly back to her waist.
- **C2:** Maya drops a bike tire onto asphalt. It lands limply with a dull thud.
- **T1:** The tire is pumped firm with air.
- **T2:** The tire is completely flat.
- **Notes:** 14w / 14w; 7w / 5w. Reverse diagnostic inferring tire inflation state from rebound vs. dull thud.

### ER12c (`reverse_rebound_inference` | `steel_bearing_height_reverse` | `outcome_swap__height_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=workshop_craft`)
- **C1:** A steel bearing falls onto a concrete floor and shoots up past waist level.
- **C2:** A steel bearing falls onto a concrete floor and barely clears the floor.
- **T1:** The bearing dropped from a tall shelf.
- **T2:** The bearing dropped from a low ledge.
- **Notes:** 14w / 13w; 7w / 7w. Object-first reverse diagnostic inferring tall vs. low drop height from rebound.

### ER12d (`reverse_rebound_inference` | `marble_drum_tension_reverse` | `outcome_swap__surface_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** A wooden marble falls onto a drum and leaps cleanly back up.
- **C2:** A wooden marble falls onto a drum and settles still right where it hits.
- **T1:** The drumhead is stretched tight.
- **T2:** The drumhead hangs loose and slack.
- **Notes:** 12w / 14w; 5w / 6w. Object-first reverse diagnostic inferring taut vs. slack drumhead from marble rebound.

### ER12e (`reverse_rebound_inference` | `inner_tubes_inflation_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=sports_playground`)
- **C1:** Two inner tubes drop onto concrete. The brown tube springs high while the gray tube flops limply immediately.
- **C2:** Two inner tubes drop onto concrete. The gray tube springs high while the brown tube flops limply immediately.
- **T1:** The gray tube is out of air.
- **T2:** The brown tube is out of air.
- **Notes:** 18w / 18w; 7w / 7w. Object-first exact word-bag swap (brown ↔ gray) reverse diagnostic querying the deflated tube.

### ER12f (`reverse_rebound_inference` | `pucks_material_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=household_everyday`)
- **C1:** Two small pucks drop onto kitchen tile. The striped puck leaps up sharply while the spotted puck flattens still.
- **C2:** Two small pucks drop onto kitchen tile. The spotted puck leaps up sharply while the striped puck flattens still.
- **T1:** The striped puck is firm rubber.
- **T2:** The spotted puck is firm rubber.
- **Notes:** 19w / 19w; 6w / 6w. Object-first exact word-bag swap (striped ↔ spotted) reverse diagnostic inferring firm rubber.

### ER12g (`reverse_rebound_inference` | `marbles_height_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=outdoors_nature`)
- **C1:** Two matching marbles drop onto flat stone. The maroon marble springs overhead while the navy marble barely hops.
- **C2:** Two matching marbles drop onto flat stone. The navy marble springs overhead while the maroon marble barely hops.
- **T1:** The navy marble fell from lower down.
- **T2:** The maroon marble fell from lower down.
- **Notes:** 18w / 18w; 7w / 7w. Object-first exact word-bag swap (maroon ↔ navy) reverse diagnostic querying the lower drop.

### ER12h (`reverse_rebound_inference` | `inner_tubes_inflation_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=primary_first` | `matched=ER12e` | `setting=sports_playground`)
- **C1:** Two inner tubes drop onto concrete. The gray tube flops limply immediately while the brown tube springs high.
- **C2:** Two inner tubes drop onto concrete. The brown tube flops limply immediately while the gray tube springs high.
- **T1:** The gray tube is out of air.
- **T2:** The brown tube is out of air.
- **Notes:** 18w / 18w; 7w / 7w. Strict mention-order twin of `ER12e`, preserving every word while naming the deflated tube first.

### ER12i (`reverse_rebound_inference` | `rubber_toy_stone_vs_mud_reverse` | `outcome_swap__surface_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=ER12a` | `setting=outdoors_nature`)
- **C1:** A bouncy rubber toy falls off a porch rail and springs high upward.
- **C2:** A bouncy rubber toy falls off a porch rail and sinks flat on impact.
- **T1:** It landed on solid rock.
- **T2:** It landed in soft wet soil.
- **Notes:** 13w / 14w; 5w / 6w. Matched target-synonym twin of `ER12a`, holding contexts fixed.

### ER12j (`reverse_rebound_inference` | `pucks_material_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=ER12f` | `setting=household_everyday`)
- **C1:** Two small pucks drop onto kitchen tile. The striped puck leaps up sharply while the spotted puck flattens still.
- **C2:** Two small pucks drop onto kitchen tile. The spotted puck leaps up sharply while the striped puck flattens still.
- **T1:** The spotted puck is soft dough.
- **T2:** The striped puck is soft dough.
- **Notes:** 19w / 19w; 6w / 6w. Matched converse-polarity twin of `ER12f`, querying the non-bouncing puck instead.

### ER12k (`reverse_rebound_inference` | `steel_bearing_height_reverse` | `outcome_swap__height_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=ER12c` | `setting=workshop_craft`)
- **C1:** A steel bearing fell onto a concrete floor and shot up past waist level.
- **C2:** A steel bearing fell onto a concrete floor and barely cleared the floor.
- **T1:** The bearing had dropped from a tall shelf.
- **T2:** The bearing had dropped from a low ledge.
- **Notes:** 14w / 13w; 8w / 8w. Matched past-tense twin of `ER12c`.

---

---

## Skill 4: `pendulum_and_oscillating_motion` (`ER13a–ER16k`, 4 sub-scenarios, 38 pairs)

*Plain definition: Tests whether the model understands periodic restoring motion—how a hanging or clamped flexible object displaced off center swings or vibrates back through the middle to the far side, how pullback size sets swing width, how shorter vs. longer length sets oscillation tempo, and how unpushed swings gradually settle at center.*

### Sub-scenario 4.1: `restoring_swing_direction_and_arc` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Displacing a hanging weight, swing, or lantern off to one side and releasing it sends it swinging back across the middle toward the opposite side, and at its highest turning peak it pauses and reverses back toward center.*

### ER13a (`restoring_swing_direction_and_arc` | `playground_swing_rear_vs_front_passive` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** An empty playground swing is drawn far to the rear and released.
- **C2:** An empty playground swing is drawn far to the front and released.
- **T1:** The swing glides forward through center.
- **T2:** The swing glides backward through center.
- **Notes:** 12w / 12w; 6w / 6w. Passive playground baseline testing opposite restoring swing direction (rear/front ↔ forward/backward).

### ER13b (`restoring_swing_direction_and_arc` | `camp_lantern_peak_vs_bottom_arc` | `stage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** A hanging camp lantern swings up to its highest turning peak.
- **C2:** A hanging camp lantern sweeps through the very bottom of its arc.
- **T1:** The lantern pauses and reverses direction.
- **T2:** The lantern moves fastest past center.
- **Notes:** 11w / 12w; 6w / 6w. Object-first outdoor baseline contrasting turning-peak reversal vs. bottom-of-arc peak speed.

### ER13c (`restoring_swing_direction_and_arc` | `hallway_lamp_rear_vs_front_tilt` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Maya tilts a hanging hallway lamp toward the rear wall and lets go.
- **C2:** Maya tilts a hanging hallway lamp toward the front door and lets go.
- **T1:** The lamp swings forward past the middle.
- **T2:** The lamp swings backward past the middle.
- **Notes:** 13w / 13w; 7w / 7w. Household baseline using 'tilts' to test opposite restoring swing direction.

### ER13d (`restoring_swing_direction_and_arc` | `brass_bell_rear_vs_front_lift` | `direction_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** Eli lifts a hanging brass bell toward the rear curtain and lets go.
- **C2:** Eli lifts a hanging brass bell toward the front row and lets go.
- **T1:** The bell sweeps forward across center.
- **T2:** The bell sweeps backward across center.
- **Notes:** 13w / 13w; 6w / 6w. Stage bell baseline using 'lifts' to test restoring motion through center.

### ER13e (`restoring_swing_direction_and_arc` | `lanterns_direction_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=outdoors_nature`)
- **C1:** Two lanterns hang on cords. Sam lifts the tan lantern rearward and the pink lantern forward before letting go.
- **C2:** Two lanterns hang on cords. Sam lifts the pink lantern rearward and the tan lantern forward before letting go.
- **T1:** The pink lantern sweeps backward through center.
- **T2:** The tan lantern sweeps backward through center.
- **Notes:** 19w / 19w; 7w / 7w. Exact word-bag swap (tan ↔ pink) querying the second-mentioned lantern's opposite sweep.

### ER13f (`restoring_swing_direction_and_arc` | `plumbs_direction_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_craft`)
- **C1:** Two plumbs hang freely. Nora holds the dotted plumb behind center and the plain plumb ahead before releasing.
- **C2:** Two plumbs hang freely. Nora holds the plain plumb behind center and the dotted plumb ahead before releasing.
- **T1:** The dotted plumb swings forward first.
- **T2:** The plain plumb swings forward first.
- **Notes:** 18w / 18w; 6w / 6w. Exact word-bag swap (dotted ↔ plain) testing behind/ahead release to forward initial swing.

### ER13g (`restoring_swing_direction_and_arc` | `lanterns_direction_swap` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=primary_first` | `matched=ER13e` | `setting=outdoors_nature`)
- **C1:** Two lanterns hang on cords. Sam lifts the pink lantern forward and the tan lantern rearward before letting go.
- **C2:** Two lanterns hang on cords. Sam lifts the tan lantern forward and the pink lantern rearward before letting go.
- **T1:** The pink lantern sweeps backward through center.
- **T2:** The tan lantern sweeps backward through center.
- **Notes:** 19w / 19w; 7w / 7w. Strict mention-order twin of `ER13e`, preserving every word while naming the backward-sweeping lantern first.

### ER13h (`restoring_swing_direction_and_arc` | `hallway_lamp_rear_vs_front_tilt` | `direction_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `matched=ER13c` | `setting=household_everyday`)
- **C1:** A hanging hallway lamp is tilted toward the rear wall and released by Maya.
- **C2:** A hanging hallway lamp is tilted toward the front door and released by Maya.
- **T1:** The lamp swings forward past the middle.
- **T2:** The lamp swings backward past the middle.
- **Notes:** 14w / 14w; 7w / 7w. Matched passive-voice twin of `ER13c`, holding targets fixed.

### ER13i (`restoring_swing_direction_and_arc` | `brass_bell_rear_vs_front_lift` | `direction_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=ER13d` | `setting=music_recreation`)
- **C1:** Eli raises a dangling brass bell toward the rear drape and releases it.
- **C2:** Eli raises a dangling brass bell toward the front seats and releases it.
- **T1:** The bell sweeps forward across center.
- **T2:** The bell sweeps backward across center.
- **Notes:** 13w / 13w; 6w / 6w. Matched synonym-predicate twin of `ER13d`, holding targets fixed.

---

### Sub-scenario 4.2: `pullback_amplitude_and_damping` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Raising or tilting a hanging object far off center creates a wide sweeping swing whereas a slight tilt produces a narrow sway, and left unpushed over time, swings gradually shrink to rest at center.*

### ER14a (`pullback_amplitude_and_damping` | `kitchen_lamp_far_vs_barely_lift` | `extent_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Ana lifts a hanging kitchen lamp far off to one side and releases it.
- **C2:** Ana lifts a hanging kitchen lamp barely off to one side and releases it.
- **T1:** The lamp sweeps across in a wide arc.
- **T2:** The lamp sways gently in a narrow path.
- **Notes:** 14w / 14w; 8w / 8w. Household baseline contrasting wide vs. minimal initial displacement amplitude.

### ER14b (`pullback_amplitude_and_damping` | `tire_swing_high_vs_slightly_tilt` | `extent_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** Leo tilts a hanging tire swing high off to one side and lets go.
- **C2:** Leo tilts a hanging tire swing slightly off to one side and lets go.
- **T1:** The tire sweeps in a huge arc.
- **T2:** The tire rocks in a tiny path.
- **Notes:** 14w / 14w; 7w / 7w. Playground baseline contrasting high vs. slight initial tilt amplitude.

### ER14c (`pullback_amplitude_and_damping` | `porch_lantern_early_vs_late_damping` | `stage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** A hanging porch lantern swings free after a wide push. It is on its very first pass.
- **C2:** A hanging porch lantern swings free after a wide push. Many calm minutes have passed since.
- **T1:** The lantern sweeps broadly side to side.
- **T2:** The lantern hangs still straight down.
- **Notes:** 17w / 16w; 7w / 6w. Sequential outdoor baseline testing natural swing damping over time.

### ER14d (`pullback_amplitude_and_damping` | `wind_chime_early_vs_late_passive` | `stage_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** A wind chime is lifted wide aside and let go. It begins its initial sweep.
- **C2:** A wind chime is lifted wide aside and let go. A quiet quarter hour goes by.
- **T1:** The chime swings far back and forth.
- **T2:** The chime rests motionless at center.
- **Notes:** 15w / 16w; 7w / 6w. Passive music baseline contrasting initial wide sweep vs. settled stillness at center.

### ER14e (`pullback_amplitude_and_damping` | `plumb_weights_amplitude_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_craft`)
- **C1:** Sam releases two hanging plumb weights. He lifted the red weight high aside and the blue weight barely aside.
- **C2:** Sam releases two hanging plumb weights. He lifted the blue weight high aside and the red weight barely aside.
- **T1:** The red weight sweeps across a wider arc.
- **T2:** The blue weight sweeps across a wider arc.
- **Notes:** 19w / 19w; 8w / 8w. Exact word-bag swap (red ↔ blue) contrasting high vs. minimal side lift.

### ER14f (`pullback_amplitude_and_damping` | `park_swings_damping_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=sports_playground`)
- **C1:** Two park swings sway alone without pushes. The green swing started moments ago while the yellow swing started minutes ago.
- **C2:** Two park swings sway alone without pushes. The yellow swing started moments ago while the green swing started minutes ago.
- **T1:** The yellow swing moves in a smaller arc.
- **T2:** The green swing moves in a smaller arc.
- **Notes:** 20w / 20w; 8w / 8w. Object-first exact word-bag swap (green ↔ yellow) querying the more-damped earlier-started swing.

### ER14g (`pullback_amplitude_and_damping` | `kitchen_lamp_far_vs_barely_lift` | `extent_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `matched=ER14a` | `setting=household_everyday`)
- **C1:** Ana lifts a hanging kitchen lamp far off to one side and releases it.
- **C2:** Ana lifts a hanging kitchen lamp barely off to one side and releases it.
- **T1:** The lamp swings across in broad strokes.
- **T2:** The lamp rocks softly in tiny steps.
- **Notes:** 14w / 14w; 7w / 7w. Matched target-synonym twin of `ER14a`, holding contexts fixed.

### ER14h (`pullback_amplitude_and_damping` | `tire_swing_high_vs_slightly_tilt` | `extent_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=ER14b` | `setting=sports_playground`)
- **C1:** Leo tilts a hanging tire swing high off to one side and lets go.
- **C2:** Leo tilts a hanging tire swing slightly off to one side and lets go.
- **T1:** The tire does not rock in a tiny path.
- **T2:** The tire does not sweep in a wide arc.
- **Notes:** 14w / 14w; 9w / 9w. Matched negated-target twin of `ER14b` on negation-free contexts.

### ER14i (`pullback_amplitude_and_damping` | `porch_lantern_early_vs_late_damping` | `stage_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `matched=ER14c` | `setting=outdoors_nature`)
- **C1:** A hanging porch lantern swung free after a wide push. It was on its very first pass.
- **C2:** A hanging porch lantern swung free after a wide push. Many calm minutes had passed since.
- **T1:** The lantern swept broadly side to side.
- **T2:** The lantern hung still straight down.
- **Notes:** 17w / 16w; 7w / 6w. Matched past-tense twin of `ER14c`.

---

### Sub-scenario 4.3: `length_and_oscillation_tempo` (9 pairs: 6 core + 3 ctrl)
*Plain goal: Holding material and weight fixed, a compact/short hanging cord or stubby flexible overhang oscillates back and forth rapidly, whereas a lengthy/trailing cord or far-jutting overhang sways slowly.*

### ER15a (`length_and_oscillation_tempo` | `plumb_weight_stubby_vs_trailing_string` | `length_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=workshop_craft`)
- **C1:** A brass plumb weight hangs on a stubby string and swings freely from a hook.
- **C2:** A brass plumb weight hangs on a lengthy string and swings freely from a hook.
- **T1:** The weight ticks back and forth quickly.
- **T2:** The weight sways back and forth slowly.
- **Notes:** 15w / 15w; 7w / 7w. Object-first workshop baseline using 'stubby'/'trailing' length synonyms.

### ER15b (`length_and_oscillation_tempo` | `clamped_ruler_overhang_tempo` | `length_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Nora flicks a clamped plastic ruler jutting barely past the desk edge.
- **C2:** Nora flicks a clamped plastic ruler jutting far past the desk edge.
- **T1:** The ruler buzzes rapidly up and down.
- **T2:** The ruler wobbles slowly up and down.
- **Notes:** 12w / 12w; 7w / 7w. Household baseline testing clamped flexible overhang length vs. vibration speed.

### ER15c (`length_and_oscillation_tempo` | `clock_pendulum_close_vs_way_down` | `length_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=music_recreation`)
- **C1:** A clock pendulum hangs close beneath its top pin and swings freely.
- **C2:** A clock pendulum hangs way down beneath its top pin and swings freely.
- **T1:** It beats in a brisk rapid rhythm.
- **T2:** It sweeps in a slow lazy rhythm.
- **Notes:** 12w / 13w; 7w / 7w. Object-first music/clock baseline (1/2 pendulum cap) using 'close'/'way down' length wording.

### ER15d (`length_and_oscillation_tempo` | `keys_compact_vs_extended_lanyard` | `length_swap__concept_swap` | `forward` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** Eli swings his keys on a compact lanyard beside a trail sign.
- **C2:** Eli swings his keys on an extended lanyard beside a trail sign.
- **T1:** The keys zip side to side swiftly.
- **T2:** The keys drift side to side slowly.
- **Notes:** 12w / 12w; 7w / 7w. Outdoor baseline using 'compact'/'extended' length wording.

### ER15e (`length_and_oscillation_tempo` | `swings_chain_length_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=sports_playground`)
- **C1:** Two swings move freely. The maroon swing hangs from short chains while the navy swing hangs from long chains.
- **C2:** Two swings move freely. The navy swing hangs from short chains while the maroon swing hangs from long chains.
- **T1:** The navy swing completes each sweep more slowly.
- **T2:** The maroon swing completes each sweep more slowly.
- **Notes:** 19w / 19w; 8w / 8w. Object-first exact word-bag swap (maroon ↔ navy) querying the second-mentioned slower swing.

### ER15f (`length_and_oscillation_tempo` | `steel_strips_overhang_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `setting=workshop_craft`)
- **C1:** Two clamped steel strips twang freely. The white strip juts barely past the vice while the black strip juts far.
- **C2:** Two clamped steel strips twang freely. The black strip juts barely past the vice while the white strip juts far.
- **T1:** The white strip vibrates faster.
- **T2:** The black strip vibrates faster.
- **Notes:** 20w / 20w; 5w / 5w. Object-first exact word-bag swap (white ↔ black) contrasting short vs. far clamped overhang.

### ER15g (`length_and_oscillation_tempo` | `swings_chain_length_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `matched=ER15e` | `setting=sports_playground`)
- **C1:** Two swings move freely. The maroon swing hangs from short chains while the navy swing hangs from long chains.
- **C2:** Two swings move freely. The navy swing hangs from short chains while the maroon swing hangs from long chains.
- **T1:** The maroon swing finishes each sweep sooner.
- **T2:** The navy swing finishes each sweep sooner.
- **Notes:** 19w / 19w; 7w / 7w. Matched converse-polarity twin of `ER15e`, querying the faster short-chain swing instead.

### ER15h (`length_and_oscillation_tempo` | `plumb_weight_stubby_vs_trailing_string` | `length_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `matched=ER15a` | `setting=workshop_craft`)
- **C1:** A brass plumb weight dangles on a brief cord and rocks freely from a peg.
- **C2:** A brass plumb weight dangles on a tall cord and rocks freely from a peg.
- **T1:** The weight ticks back and forth quickly.
- **T2:** The weight sways back and forth slowly.
- **Notes:** 15w / 15w; 7w / 7w. Matched synonym-predicate twin of `ER15a`, holding targets fixed.

### ER15i (`length_and_oscillation_tempo` | `keys_compact_vs_extended_lanyard` | `length_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `matched=ER15d` | `setting=outdoors_nature`)
- **C1:** Eli swings his keys on a compact lanyard beside a trail sign.
- **C2:** Eli swings his keys on an extended lanyard beside a trail sign.
- **T1:** The keys do not drift back and forth slowly.
- **T2:** The keys do not zip back and forth quickly.
- **Notes:** 12w / 12w; 9w / 9w. Matched negated-target twin of `ER15d` on negation-free contexts.

---

### Sub-scenario 4.4: `reverse_oscillation_inference` (11 pairs: 7 core + 4 ctrl)
*Plain goal: Working backward—observing a rapid vs. slow oscillation tempo, a wide vs. narrow swing arc, or initial passing direction reveals which cord/overhang is shorter vs. longer, which side lift was wider, or which side it started from.*

### ER16a (`reverse_oscillation_inference` | `plastic_strip_vibration_reverse` | `outcome_swap__length_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=household_everyday`)
- **C1:** Flicked downward at the desk edge, a clamped plastic strip buzzes rapidly up and down.
- **C2:** Flicked downward at the desk edge, a clamped plastic strip wobbles slowly up and down.
- **T1:** Only a stubby tip overhangs the edge.
- **T2:** An extended section overhangs the edge.
- **Notes:** 15w / 15w; 7w / 6w. Reverse diagnostic inferring stubby vs. extended clamped overhang from vibration tempo.

### ER16b (`reverse_oscillation_inference` | `park_swing_tempo_reverse` | `outcome_swap__length_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=sports_playground`)
- **C1:** An empty swing rocks back and forth in quick rapid beats.
- **C2:** An empty swing rocks back and forth in slow lazy sweeps.
- **T1:** Its chains are quite brief.
- **T2:** Its chains are very lengthy.
- **Notes:** 11w / 11w; 5w / 5w. Object-first reverse diagnostic inferring brief vs. lengthy swing chains from tempo.

### ER16c (`reverse_oscillation_inference` | `camp_lantern_direction_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=outdoors_nature`)
- **C1:** Maya lets go of a hanging camp lantern. Right away it sweeps swiftly forward through center.
- **C2:** Maya lets go of a hanging camp lantern. Right away it sweeps swiftly backward through center.
- **T1:** Maya held the lantern toward the rear first.
- **T2:** Maya held the lantern toward the front first.
- **Notes:** 16w / 16w; 8w / 8w. Reverse diagnostic inferring starting side (rear/front) from opposite initial sweep (forward/backward).

### ER16d (`reverse_oscillation_inference` | `brass_plumb_amplitude_reverse` | `outcome_swap__extent_swap` | `reverse_diagnostic` | `tier=simple_baseline` | `setting=workshop_craft`)
- **C1:** Sam frees a hanging brass plumb from his hand. It sweeps wide across the whole bench.
- **C2:** Sam frees a hanging brass plumb from his hand. It trembles barely past the middle.
- **T1:** Sam raised the plumb far aside first.
- **T2:** Sam raised the plumb slightly aside first.
- **Notes:** 16w / 15w; 7w / 7w. Reverse diagnostic inferring wide vs. slight initial lift from observed swing arc.

### ER16e (`reverse_oscillation_inference` | `wind_chimes_amplitude_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=music_recreation`)
- **C1:** Maya lets go of two wind chimes. The crimson chime sweeps wide while the violet chime barely sways.
- **C2:** Maya lets go of two wind chimes. The violet chime sweeps wide while the crimson chime barely sways.
- **T1:** Maya lifted the crimson chime farther aside first.
- **T2:** Maya lifted the violet chime farther aside first.
- **Notes:** 18w / 18w; 8w / 8w. Active exact word-bag swap (crimson ↔ violet) reverse diagnostic inferring larger lift.

### ER16f (`reverse_oscillation_inference` | `kitchen_lamps_tempo_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=household_everyday`)
- **C1:** Two hanging kitchen lamps sway freely. The striped lamp beats briskly while the spotted lamp drifts slowly.
- **C2:** Two hanging kitchen lamps sway freely. The spotted lamp beats briskly while the striped lamp drifts slowly.
- **T1:** The spotted lamp hangs on a lengthier cord.
- **T2:** The striped lamp hangs on a lengthier cord.
- **Notes:** 17w / 17w; 8w / 8w. Object-first exact word-bag swap (striped ↔ spotted) reverse diagnostic querying the slower longer cord.

### ER16g (`reverse_oscillation_inference` | `porch_bells_direction_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `tier=binding_control` | `setting=music_recreation`)
- **C1:** Two stage bells swing free. The dotted bell glides backward first while the plain bell glides forward first.
- **C2:** Two stage bells swing free. The plain bell glides backward first while the dotted bell glides forward first.
- **T1:** The dotted bell started out in front.
- **T2:** The plain bell started out in front.
- **Notes:** 18w / 18w; 7w / 7w. Object-first exact word-bag swap (dotted ↔ plain) reverse diagnostic inferring front starting side.

### ER16h (`reverse_oscillation_inference` | `wind_chimes_amplitude_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=mention_order` | `mention_order=secondary_first` | `matched=ER16e` | `setting=music_recreation`)
- **C1:** Maya lets go of two wind chimes. The violet chime barely sways while the crimson chime sweeps wide.
- **C2:** Maya lets go of two wind chimes. The crimson chime barely sways while the violet chime sweeps wide.
- **T1:** Maya lifted the crimson chime farther aside first.
- **T2:** Maya lifted the violet chime farther aside first.
- **Notes:** 18w / 18w; 8w / 8w. Strict mention-order twin of `ER16e`, preserving every word while naming the wide-sweeping chime second.

### ER16i (`reverse_oscillation_inference` | `plastic_strip_vibration_reverse` | `outcome_swap__length_swap` | `reverse_diagnostic` | `control=target_synonym` | `target_synonym=synonym` | `matched=ER16a` | `setting=household_everyday`)
- **C1:** Flicked downward at the desk edge, a clamped plastic strip buzzes rapidly up and down.
- **C2:** Flicked downward at the desk edge, a clamped plastic strip wobbles slowly up and down.
- **T1:** Only a brief piece juts past the desk.
- **T2:** A lengthy span juts past the desk.
- **Notes:** 15w / 15w; 8w / 7w. Matched target-synonym twin of `ER16a`, holding contexts fixed.

### ER16j (`reverse_oscillation_inference` | `kitchen_lamps_tempo_reverse_swap` | `role_swap__variable_swap` | `reverse_diagnostic` | `control=target_polarity` | `target_polarity=converse` | `matched=ER16f` | `setting=household_everyday`)
- **C1:** Two hanging kitchen lamps sway freely. The striped lamp beats briskly while the spotted lamp drifts slowly.
- **C2:** Two hanging kitchen lamps sway freely. The spotted lamp beats briskly while the striped lamp drifts slowly.
- **T1:** The striped lamp hangs on a briefer cord.
- **T2:** The spotted lamp hangs on a briefer cord.
- **Notes:** 17w / 17w; 8w / 8w. Matched converse-polarity twin of `ER16f`, querying the faster short-cord lamp instead.

### ER16k (`reverse_oscillation_inference` | `camp_lantern_direction_reverse` | `outcome_swap__direction_swap` | `reverse_diagnostic` | `control=tense` | `tense=past` | `matched=ER16c` | `setting=outdoors_nature`)
- **C1:** Maya let go of a hanging camp lantern. Right away it swept swiftly forward through center.
- **C2:** Maya let go of a hanging camp lantern. Right away it swept swiftly backward through center.
- **T1:** Maya had held the lantern toward the rear first.
- **T2:** Maya had held the lantern toward the front first.
- **Notes:** 16w / 16w; 9w / 9w. Matched past-tense twin of `ER16c`.

---

---

## Skill 5: `elasticity_and_restoring_motion_dissociation` (`ER17a–ER20k`, 4 sub-scenarios, 43 pairs)

*Plain definition: Tests whether the model tracks the true elastic or restoring physical driver (material elasticity, active tension, rebound restitution, hanging length) when crossed 1-to-1 against salient confounders (size, thickness, or weight) using matched aligned vs. conflicting cue pairs.*

### Sub-scenario 5.1: `recovery_elasticity_vs_size` (10 pairs: 6 core + 4 ctrl)
*Plain goal: Elastic recovery depends on material elasticity rather than size or thickness—a thin elastic rod, strip, or small foam pad springs back to shape, whereas a thick bulky bar of wax, clay, or dough stays deformed.*

### ER17a (`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=ER17b` | `setting=workshop_craft` | `grid=ER17` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Maya flexes two rods before releasing. The thick brown rod is elastic while the thin gray rod is wax.
- **C2:** Maya flexes two rods before releasing. The thick gray rod is elastic while the thin brown rod is wax.
- **T1:** Only the brown rod straightens out.
- **T2:** Only the gray rod straightens out.
- **Notes:** 19w / 19w; 6w / 6w. Aligned-cue baseline paired with ER17b on identical targets (thick + elastic vs. thin + wax).

### ER17b (`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=ER17a` | `setting=workshop_craft` | `grid=ER17` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Maya flexes two rods before releasing. The thin brown rod is elastic while the thick gray rod is wax.
- **C2:** Maya flexes two rods before releasing. The thin gray rod is elastic while the thick brown rod is wax.
- **T1:** Only the brown rod straightens out.
- **T2:** Only the gray rod straightens out.
- **Notes:** 19w / 19w; 6w / 6w. Conflicting-cue twin of ER17a on identical targets; defeats a thick-recovers heuristic.

### ER17c (`recovery_elasticity_vs_size` | `foam_cube_vs_dough_block_size_conflict` | `property_size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=household_everyday`)
- **C1:** Eli squishes a tiny springy foam sponge in his palm and opens his hand.
- **C2:** Eli squishes a huge heavy bread dough loaf in his palm and opens his hand.
- **T1:** It puffs back to full thickness.
- **T2:** It stays dented out of shape.
- **Notes:** 14w / 15w; 6w / 6w. Single-object conflicting baseline opposing tiny springy foam against huge dough block.

### ER17d (`recovery_elasticity_vs_size` | `seat_pad_vs_sandbag_size_conflict` | `property_size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=sports_playground`)
- **C1:** Pressed down hard then freed, a slim elastic pad sits on a bench.
- **C2:** Pressed down hard then freed, a bulky cloth sandbag sits on a bench.
- **T1:** It swells back plump right away.
- **T2:** It stays slumped out of shape.
- **Notes:** 13w / 13w; 6w / 6w. Object-first conflicting baseline opposing slim elastic pad against bulky sandbag.

### ER17e (`recovery_elasticity_vs_size` | `sticks_plastic_vs_wax_size_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=outdoors_nature`)
- **C1:** Bowed sideways then freed, the wide white stick is wax and the slim black stick is springy plastic.
- **C2:** Bowed sideways then freed, the wide black stick is wax and the slim white stick is springy plastic.
- **T1:** The black stick straightens with a crisp snap.
- **T2:** The white stick straightens with a crisp snap.
- **Notes:** 18w / 18w; 8w / 8w. Object-first conflicting exact word-bag swap (purple ↔ teal) querying second-mentioned slim elastic stick.

### ER17f (`recovery_elasticity_vs_size` | `loops_rubber_vs_putty_size_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=music_recreation`)
- **C1:** Nora tugs two loops wide then lets go. One thin red silicone loop sits beside a thick blue putty loop.
- **C2:** Nora tugs two loops wide then lets go. One thin blue silicone loop sits beside a thick red putty loop.
- **T1:** The red loop returns to its resting size.
- **T2:** The blue loop returns to its resting size.
- **Notes:** 20w / 20w; 8w / 8w. Conflicting exact word-bag swap (red ↔ blue) opposing thin silicone loop against thick putty loop.

### ER17g (`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_aligned` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=aligned` | `matched=ER17a, ER17h` | `setting=workshop_craft` | `grid=ER17` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Maya flexes two rods before releasing. The thin gray rod is wax while the thick brown rod is elastic.
- **C2:** Maya flexes two rods before releasing. The thin brown rod is wax while the thick gray rod is elastic.
- **T1:** Only the brown rod straightens out.
- **T2:** Only the gray rod straightens out.
- **Notes:** 19w / 19w; 6w / 6w. Strict mention-order twin of `ER17a` (aligned, elastic rod second); completes 2×2 grid with `ER17a`, `ER17b`, `ER17h`.

### ER17h (`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_conflicting` | `role_swap__variable_swap` | `forward` | `control=mention_order` | `mention_order=secondary_first` | `cue_alignment=conflicting` | `matched=ER17b, ER17g` | `setting=workshop_craft` | `grid=ER17` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Maya flexes two rods before releasing. The thick gray rod is wax while the thin brown rod is elastic.
- **C2:** Maya flexes two rods before releasing. The thick brown rod is wax while the thin gray rod is elastic.
- **T1:** Only the brown rod straightens out.
- **T2:** Only the gray rod straightens out.
- **Notes:** 19w / 19w; 6w / 6w. Strict mention-order twin of `ER17b` (conflicting, elastic rod second); completes 2×2 grid with `ER17a`, `ER17b`, `ER17g`.

### ER17i (`recovery_elasticity_vs_size` | `foam_cube_vs_dough_block_size_conflict` | `property_size_swap__concept_swap` | `forward` | `control=context_voice` | `context_voice=passive` | `cue_alignment=conflicting` | `matched=ER17c` | `setting=household_everyday`)
- **C1:** A tiny springy foam sponge is squished by Eli in his palm before he lets go.
- **C2:** A huge heavy bread dough loaf is squished by Eli in his palm before he lets go.
- **T1:** It puffs back to full thickness.
- **T2:** It stays dented out of shape.
- **Notes:** 16w / 17w; 6w / 6w. Matched passive-voice twin of `ER17c`, holding targets fixed.

### ER17j (`recovery_elasticity_vs_size` | `seat_pad_vs_sandbag_size_conflict` | `property_size_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=ER17d` | `setting=sports_playground`)
- **C1:** Squashed down firmly then released, a thin springy cushion rests on a bench.
- **C2:** Squashed down firmly then released, a heavy linen sandbag rests on a bench.
- **T1:** It swells back plump right away.
- **T2:** It stays slumped out of shape.
- **Notes:** 13w / 13w; 6w / 6w. Matched synonym-predicate twin of `ER17d`, holding targets fixed.

---

### Sub-scenario 5.2: `active_stretch_vs_cord_thickness` (11 pairs: 6 core + 5 ctrl)
*Plain goal: Restoring snap-back comes from active elastic stretch rather than cord thickness—a slim elastic cord stretched taut zips back sharply on release, whereas a thick cord hanging slack barely moves.*

### ER18a (`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=ER18b` | `setting=outdoors_nature` | `grid=ER18` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Sam unhooks two elastic cords. The thick purple cord is stretched taut while the thin teal cord hangs slack.
- **C2:** Sam unhooks two elastic cords. The thick teal cord is stretched taut while the thin purple cord hangs slack.
- **T1:** The purple cord recoils with a sharp snap.
- **T2:** The teal cord recoils with a sharp snap.
- **Notes:** 19w / 19w; 8w / 8w. Aligned-cue baseline paired with ER18b on identical targets (thick + taut vs. thin + slack).

### ER18b (`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=ER18a` | `setting=outdoors_nature` | `grid=ER18` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Sam unhooks two elastic cords. The thin purple cord is stretched taut while the thick teal cord hangs slack.
- **C2:** Sam unhooks two elastic cords. The thin teal cord is stretched taut while the thick purple cord hangs slack.
- **T1:** The purple cord recoils with a sharp snap.
- **T2:** The teal cord recoils with a sharp snap.
- **Notes:** 19w / 19w; 8w / 8w. Conflicting-cue twin of ER18a on identical targets; defeats a thick-cord-snaps heuristic.

### ER18c (`active_stretch_vs_cord_thickness` | `guitar_string_thin_taut_vs_thick_loose` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=music_recreation`)
- **C1:** Ana unhooks a thin taut guitar string from its peg.
- **C2:** Ana unhooks a thick loose guitar string from its peg.
- **T1:** The string snaps back crisply.
- **T2:** The string drops limp right down.
- **Notes:** 10w / 10w; 5w / 6w. Single-object conflicting music baseline opposing thin taut string against thick loose string.

### ER18d (`active_stretch_vs_cord_thickness` | `bench_strap_slim_taut_vs_heavy_slack` | `state_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=workshop_craft`)
- **C1:** A slim elastic strap pulled taut slips off a workbench clamp.
- **C2:** A heavy thick tow strap left slack slips off a workbench clamp.
- **T1:** It recoils back in a flash.
- **T2:** It settles gently onto the floor.
- **Notes:** 11w / 12w; 6w / 6w. Object-first conflicting craft baseline opposing slim taut strap against thick slack strap.

### ER18e (`active_stretch_vs_cord_thickness` | `gym_straps_tension_thickness_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=sports_playground`)
- **C1:** Leo frees two gym straps at once. One bulky maroon strap hangs slack beside a slim taut navy strap.
- **C2:** Leo frees two gym straps at once. One bulky navy strap hangs slack beside a slim taut maroon strap.
- **T1:** The navy strap darts back immediately.
- **T2:** The maroon strap darts back immediately.
- **Notes:** 19w / 19w; 6w / 6w. Conflicting exact word-bag swap (maroon ↔ navy) querying the second-mentioned slim taut strap.

### ER18f (`active_stretch_vs_cord_thickness` | `luggage_bands_tension_thickness_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=household_everyday`)
- **C1:** Maya releases two luggage bands. A slim dotted band starts stretched tight and a thick plain band stays loose.
- **C2:** Maya releases two luggage bands. A slim plain band starts stretched tight and a thick dotted band stays loose.
- **T1:** The dotted band whips back in a flash.
- **T2:** The plain band whips back in a flash.
- **Notes:** 19w / 19w; 8w / 8w. Conflicting exact word-bag swap (dotted ↔ plain) opposing slim tight band against thick loose band.

### ER18g (`active_stretch_vs_cord_thickness` | `guitar_string_thin_taut_vs_thick_loose` | `state_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=ER18c` | `setting=music_recreation`)
- **C1:** Ana unhooks a thin taut guitar string from its peg.
- **C2:** Ana unhooks a thick loose guitar string from its peg.
- **T1:** The string zips back swiftly.
- **T2:** The string falls slack without recoil.
- **Notes:** 10w / 10w; 5w / 6w. Matched target-synonym twin of `ER18c`, holding contexts fixed.

### ER18h (`active_stretch_vs_cord_thickness` | `bench_strap_slim_taut_vs_heavy_slack` | `state_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=ER18d` | `setting=workshop_craft`)
- **C1:** A slim elastic strap pulled taut slips off a workbench clamp.
- **C2:** A heavy thick tow strap left slack slips off a workbench clamp.
- **T1:** It does not settle gently down.
- **T2:** It does not recoil back swiftly.
- **Notes:** 11w / 12w; 6w / 6w. Matched negated-target twin of `ER18d` on negation-free contexts.

### ER18i (`active_stretch_vs_cord_thickness` | `gym_straps_tension_thickness_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=ER18e` | `setting=sports_playground`)
- **C1:** Leo frees two gym straps at once. One bulky maroon strap hangs slack beside a slim taut navy strap.
- **C2:** Leo frees two gym straps at once. One bulky navy strap hangs slack beside a slim taut maroon strap.
- **T1:** The maroon strap stays limp and still.
- **T2:** The navy strap stays limp and still.
- **Notes:** 19w / 19w; 7w / 7w. Matched converse-polarity twin of `ER18e`, querying the bulky slack strap instead.

### ER18j (`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=ER18a` | `setting=outdoors_nature` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=ER18` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Sam unhooks two elastic cords. The thin teal cord hangs slack while the thick purple cord is stretched taut.
- **C2:** Sam unhooks two elastic cords. The thin purple cord hangs slack while the thick teal cord is stretched taut.
- **T1:** The purple cord recoils with a sharp snap.
- **T2:** The teal cord recoils with a sharp snap.
- **Notes:** 19w / 19w; 8w / 8w. Matched to `ER18a`. Reverse the order of the two objects.

### ER18k (`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=ER18b` | `setting=outdoors_nature` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=ER18` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Sam unhooks two elastic cords. The thick teal cord hangs slack while the thin purple cord is stretched taut.
- **C2:** Sam unhooks two elastic cords. The thick purple cord hangs slack while the thin teal cord is stretched taut.
- **T1:** The purple cord recoils with a sharp snap.
- **T2:** The teal cord recoils with a sharp snap.
- **Notes:** 19w / 19w; 8w / 8w. Matched to `ER18b`. Reverse the order of the two objects.

---

### Sub-scenario 5.3: `rebound_elasticity_vs_size_or_weight` (11 pairs: 6 core + 5 ctrl)
*Plain goal: Rebound height depends on elasticity rather than size or weight—a small light bouncy object dropped onto stone rebounds far higher than a large heavy clay lump, sandbag, or putty block.*

### ER19a (`rebound_elasticity_vs_size_or_weight` | `rubber_bead_vs_clay_lump_size_conflict` | `property_size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=household_everyday`)
- **C1:** Nora drops a tiny bouncy rubber pellet onto stone tile from waist height.
- **C2:** Nora drops a huge heavy clay chunk onto stone tile from waist height.
- **T1:** It springs far off the floor.
- **T2:** It lands flat with a dull thud.
- **Notes:** 13w / 13w; 6w / 7w. Single-object conflicting baseline opposing tiny bouncy rubber bead against huge heavy clay lump.

### ER19b (`rebound_elasticity_vs_size_or_weight` | `glass_marble_vs_sandbag_size_conflict` | `property_size_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=sports_playground`)
- **C1:** Falling onto gym hardwood, a small light glass marble strikes the floor.
- **C2:** Falling onto gym hardwood, a large heavy sandbag strikes the floor.
- **T1:** It leaps briskly upward.
- **T2:** It stays settled flat.
- **Notes:** 12w / 11w; 4w / 4w. Object-first conflicting gym baseline opposing small glass marble against large heavy sandbag.

### ER19c (`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=ER19d` | `setting=outdoors_nature` | `grid=ER19` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Dropped onto granite, the large crimson puck is firm rubber while the small violet puck is soft dough.
- **C2:** Dropped onto granite, the large violet puck is firm rubber while the small crimson puck is soft dough.
- **T1:** The crimson puck hops much higher.
- **T2:** The violet puck hops much higher.
- **Notes:** 18w / 18w; 6w / 6w. Aligned-cue baseline paired with ER19d on identical targets (large + rubber vs. small + dough).

### ER19d (`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=ER19c` | `setting=outdoors_nature` | `grid=ER19` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Dropped onto granite, the small crimson puck is firm rubber while the large violet puck is soft dough.
- **C2:** Dropped onto granite, the small violet puck is firm rubber while the large crimson puck is soft dough.
- **T1:** The crimson puck hops much higher.
- **T2:** The violet puck hops much higher.
- **Notes:** 18w / 18w; 6w / 6w. Conflicting-cue twin of ER19c on identical targets; defeats a larger-bounces-higher heuristic.

### ER19e (`rebound_elasticity_vs_size_or_weight` | `pucks_clay_vs_rubber_size_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=sports_playground`)
- **C1:** Two pucks hit concrete together. One large tan clay puck drops beside a small bouncy pink acrylic puck.
- **C2:** Two pucks hit concrete together. One large pink clay puck drops beside a small bouncy tan acrylic puck.
- **T1:** The pink puck pops up cleanly from concrete.
- **T2:** The tan puck pops up cleanly from concrete.
- **Notes:** 18w / 18w; 8w / 8w. Object-first conflicting exact word-bag swap (tan ↔ pink) querying the second-mentioned small rubber puck.

### ER19f (`rebound_elasticity_vs_size_or_weight` | `rings_nylon_vs_putty_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=workshop_craft`)
- **C1:** Eli drops two rings onto steel. A light white nylon ring falls next to a heavy black putty ring.
- **C2:** Eli drops two rings onto steel. A light black nylon ring falls next to a heavy white putty ring.
- **T1:** The white ring kicks high off steel.
- **T2:** The black ring kicks high off steel.
- **Notes:** 19w / 19w; 7w / 7w. Conflicting exact word-bag swap (white ↔ black) opposing light nylon ring against heavy putty ring.

### ER19g (`rebound_elasticity_vs_size_or_weight` | `rubber_bead_vs_clay_lump_size_conflict` | `property_size_swap__concept_swap` | `forward` | `control=synonym_predicate` | `synonym_predicate=synonym` | `cue_alignment=conflicting` | `matched=ER19a` | `setting=household_everyday`)
- **C1:** Nora releases a small elastic rubber pellet over stone tile from waist height.
- **C2:** Nora releases a large massive clay hunk over stone tile from waist height.
- **T1:** It springs far off the floor.
- **T2:** It lands flat with a dull thud.
- **Notes:** 13w / 13w; 6w / 7w. Matched synonym-predicate twin of `ER19a`, holding targets fixed.

### ER19h (`rebound_elasticity_vs_size_or_weight` | `glass_marble_vs_sandbag_size_conflict` | `property_size_swap__concept_swap` | `forward` | `control=target_form` | `target_form=negated` | `cue_alignment=conflicting` | `matched=ER19b` | `setting=sports_playground`)
- **C1:** Falling onto gym hardwood, a small light glass marble strikes the floor.
- **C2:** Falling onto gym hardwood, a large heavy sandbag strikes the floor.
- **T1:** It does not stay settled flat.
- **T2:** It does not leap back upward.
- **Notes:** 12w / 11w; 6w / 6w. Matched negated-target twin of `ER19b` on negation-free contexts.

### ER19i (`rebound_elasticity_vs_size_or_weight` | `pucks_clay_vs_rubber_size_conflict_swap` | `role_swap__variable_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=ER19e` | `setting=sports_playground`)
- **C1:** Two pucks hit concrete together. One large tan clay puck dropped beside a small bouncy pink acrylic puck.
- **C2:** Two pucks hit concrete together. One large pink clay puck dropped beside a small bouncy tan acrylic puck.
- **T1:** The pink puck popped up cleanly from concrete.
- **T2:** The tan puck popped up cleanly from concrete.
- **Notes:** 18w / 18w; 8w / 8w. Matched past-tense twin of `ER19e`.

### ER19j (`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=ER19c` | `setting=outdoors_nature` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=ER19` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Dropped onto granite, the small violet puck is soft dough while the large crimson puck is firm rubber.
- **C2:** Dropped onto granite, the small crimson puck is soft dough while the large violet puck is firm rubber.
- **T1:** The crimson puck hops much higher.
- **T2:** The violet puck hops much higher.
- **Notes:** 18w / 18w; 6w / 6w. Matched to `ER19c`. Reverse the order of the two objects.

### ER19k (`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=ER19d` | `setting=outdoors_nature` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=ER19` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Dropped onto granite, the large violet puck is soft dough while the small crimson puck is firm rubber.
- **C2:** Dropped onto granite, the large crimson puck is soft dough while the small violet puck is firm rubber.
- **T1:** The crimson puck hops much higher.
- **T2:** The violet puck hops much higher.
- **Notes:** 18w / 18w; 6w / 6w. Matched to `ER19d`. Reverse the order of the two objects.

---

### Sub-scenario 5.4: `pendulum_length_vs_weight` (11 pairs: 6 core + 5 ctrl)
*Plain goal: A hanging weight's oscillation tempo is governed by cord length rather than weight—a compact heavy weight on a short/stubby cord swings back and forth faster than a compact light weight on a long/trailing cord.*

### ER20a (`pendulum_length_vs_weight` | `stones_length_weight_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=ER20b` | `setting=workshop_craft` | `grid=ER20` | `row_factor=aligned` | `column_factor=correct_first`)
- **C1:** Swinging freely, the light green stone has a short string while the heavy yellow stone has a long string.
- **C2:** Swinging freely, the light yellow stone has a short string while the heavy green stone has a long string.
- **T1:** The green stone completes each swing sooner.
- **T2:** The yellow stone completes each swing sooner.
- **Notes:** 19w / 19w; 7w / 7w. Compare swing periods while varying weight and string length.

### ER20b (`pendulum_length_vs_weight` | `stones_length_weight_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=ER20a` | `setting=workshop_craft` | `grid=ER20` | `row_factor=conflicting` | `column_factor=correct_first`)
- **C1:** Swinging freely, the heavy green stone has a short string while the light yellow stone has a long string.
- **C2:** Swinging freely, the heavy yellow stone has a short string while the light green stone has a long string.
- **T1:** The green stone completes each swing sooner.
- **T2:** The yellow stone completes each swing sooner.
- **Notes:** 19w / 19w; 7w / 7w. Compare swing periods while varying weight and string length.

### ER20c (`pendulum_length_vs_weight` | `lantern_heavy_stubby_vs_light_trailing` | `length_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=outdoors_nature`)
- **C1:** A heavy iron lantern swings on a stubby cord beneath a porch beam.
- **C2:** A light tin lantern swings on a lengthy cord beneath a porch beam.
- **T1:** Each full swing takes little time.
- **T2:** Each full swing takes a long time.
- **Notes:** 13w / 13w; 6w / 7w. Single-object conflicting outdoor baseline using 'stubby'/'trailing' cord lengths.

### ER20d (`pendulum_length_vs_weight` | `chime_heavy_close_vs_light_way_down` | `length_weight_swap__concept_swap` | `forward` | `tier=simple_baseline` | `cue_alignment=conflicting` | `setting=music_recreation`)
- **C1:** A heavy brass wind chime hangs close under its hook and swings freely.
- **C2:** A light wood wind chime hangs way down under its hook and swings freely.
- **T1:** Each swing takes little time.
- **T2:** Each swing takes a long time.
- **Notes:** 13w / 14w; 5w / 6w. Single-object conflicting music baseline contrasting heavy close chime vs. light low-hung chime.

### ER20e (`pendulum_length_vs_weight` | `keys_length_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=household_everyday`)
- **C1:** Two keys sway freely. One light striped key hangs way down beside a heavy spotted key close up.
- **C2:** Two keys sway freely. One light spotted key hangs way down beside a heavy striped key close up.
- **T1:** The spotted key completes each swing sooner.
- **T2:** The striped key completes each swing sooner.
- **Notes:** 18w / 18w; 7w / 7w. Object-first conflicting exact word-bag swap (striped ↔ spotted) querying the second-mentioned heavy close key.

### ER20f (`pendulum_length_vs_weight` | `gym_rings_length_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `tier=binding_control` | `cue_alignment=conflicting` | `setting=sports_playground`)
- **C1:** Two gym rings sway freely. The heavy red ring has short ropes while the light blue ring has lengthy ropes.
- **C2:** Two gym rings sway freely. The heavy blue ring has short ropes while the light red ring has lengthy ropes.
- **T1:** The red ring completes each swing sooner.
- **T2:** The blue ring completes each swing sooner.
- **Notes:** 20w / 20w; 7w / 7w. Compare swing periods for short and long ropes.

### ER20g (`pendulum_length_vs_weight` | `lantern_heavy_stubby_vs_light_trailing` | `length_weight_swap__concept_swap` | `forward` | `control=target_synonym` | `target_synonym=synonym` | `cue_alignment=conflicting` | `matched=ER20c` | `setting=outdoors_nature`)
- **C1:** A heavy iron lantern swings on a stubby cord beneath a porch beam.
- **C2:** A light tin lantern swings on a lengthy cord beneath a porch beam.
- **T1:** It makes many swings in a minute.
- **T2:** It makes few swings in a minute.
- **Notes:** 13w / 13w; 7w / 7w. Matched target-synonym twin of `ER20c`, holding contexts fixed.

### ER20h (`pendulum_length_vs_weight` | `gym_rings_length_weight_conflict_swap` | `role_swap__variable_swap` | `forward` | `control=target_polarity` | `target_polarity=converse` | `cue_alignment=conflicting` | `matched=ER20f` | `setting=sports_playground`)
- **C1:** Two gym rings sway freely. The heavy red ring has short ropes while the light blue ring has lengthy ropes.
- **C2:** Two gym rings sway freely. The heavy blue ring has short ropes while the light red ring has lengthy ropes.
- **T1:** The blue ring takes longer per swing.
- **T2:** The red ring takes longer per swing.
- **Notes:** 20w / 20w; 7w / 7w. Compare swing periods for short and long ropes.

### ER20i (`pendulum_length_vs_weight` | `chime_heavy_close_vs_light_way_down` | `length_weight_swap__concept_swap` | `forward` | `control=tense` | `tense=past` | `cue_alignment=conflicting` | `matched=ER20d` | `setting=music_recreation`)
- **C1:** A heavy brass wind chime hung close under its hook and swung freely.
- **C2:** A light wood wind chime hung way down under its hook and swung freely.
- **T1:** Each swing took little time.
- **T2:** Each swing took a long time.
- **Notes:** 13w / 14w; 5w / 6w. Matched past-tense twin of `ER20d`.

### ER20j (`pendulum_length_vs_weight` | `stones_length_weight_aligned` | `role_swap__variable_swap` | `forward` | `cue_alignment=aligned` | `matched=ER20a` | `setting=workshop_craft` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=ER20` | `row_factor=aligned` | `column_factor=correct_second`)
- **C1:** Swinging freely, the heavy yellow stone has a long string while the light green stone has a short string.
- **C2:** Swinging freely, the heavy green stone has a long string while the light yellow stone has a short string.
- **T1:** The green stone completes each swing sooner.
- **T2:** The yellow stone completes each swing sooner.
- **Notes:** 19w / 19w; 7w / 7w. Matched to `ER20a`. Reverse the order of the two objects.

### ER20k (`pendulum_length_vs_weight` | `stones_length_weight_conflicting` | `role_swap__variable_swap` | `forward` | `cue_alignment=conflicting` | `matched=ER20b` | `setting=workshop_craft` | `control=mention_order` | `supplement=dissociation` | `mention_order=secondary_first` | `grid=ER20` | `row_factor=conflicting` | `column_factor=correct_second`)
- **C1:** Swinging freely, the light yellow stone has a long string while the heavy green stone has a short string.
- **C2:** Swinging freely, the light green stone has a long string while the heavy yellow stone has a short string.
- **T1:** The green stone completes each swing sooner.
- **T2:** The yellow stone completes each swing sooner.
- **Notes:** 19w / 19w; 7w / 7w. Matched to `ER20b`. Reverse the order of the two objects.

---
