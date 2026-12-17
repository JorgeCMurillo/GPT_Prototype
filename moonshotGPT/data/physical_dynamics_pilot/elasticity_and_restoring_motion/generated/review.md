# Physical dynamics: elasticity_and_restoring_motion

Compiled release `physical_dynamics_v0_4` containing **195 pairs** across **1 family**, **5 skills**, **20 sub-scenarios**, and **124 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `elasticity_and_restoring_motion` | `elastic_recovery_and_shape_return` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `elasticity_and_restoring_motion` | `stored_elastic_energy_and_recoil` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `elasticity_and_restoring_motion` | `elastic_rebound_and_bouncing` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `elasticity_and_restoring_motion` | `pendulum_and_oscillating_motion` | 4 | 25 | 38 (25 + 13) | 20.00% |
| `elasticity_and_restoring_motion` | `elasticity_and_restoring_motion_dissociation` | 4 | 24 | 43 (24 + 19) | 20.00% |

## Family: `elasticity_and_restoring_motion` (124 scenes, 195 pairs)

### ER01a (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `silicone_vs_dough_strip_stretch` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:8/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya pulls a strip of elastic silicone outward and releases it.

**Context2:** Maya pulls a strip of soft dough outward and releases it.

**Target1:** The strip snaps back to its original length.

**Target2:** The strip stays stretched out and long.

Review: 11w / 11w; 8w / 7w. Household baseline isolating elastic silicone length recovery vs. soft dough staying drawn out.

### ER01b (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `gym_loop_rubber_vs_clay_tug` | design=`material_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** A gymnast tugs an elastic rubber loop outward and lets go.

**Context2:** A gymnast tugs a soft clay loop outward and lets go.

**Target1:** The loop shrinks back to size.

**Target2:** The loop stays drawn out wide.

Review: 11w / 11w; 6w / 6w. Sports baseline contrasting elastic rubber loop contraction vs. soft clay staying extended.

### ER01c (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `rubber_vs_taffy_ring_stretch` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Eli stretches an elastic rubber ring wide between his thumbs and lets go.

**Context2:** Eli stretches a warm taffy ring wide between his thumbs and lets go.

**Target1:** The ring pulls back small again.

**Target2:** The ring remains wide and loose.

Review: 13w / 13w; 6w / 6w. Recreation baseline contrasting elastic ring recovery vs. warm taffy staying extended.

### ER01d (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `latex_vs_putty_ring_passive` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:7/6 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** A springy latex ring is tugged wide apart and released.

**Context2:** A soft putty ring is tugged wide apart and released.

**Target1:** The ring contracts to a tight circle.

**Target2:** The ring stays pulled out far.

Review: 10w / 10w; 7w / 6w. Passive object-first craft baseline contrasting latex contraction vs. soft putty deformation.

### ER01e (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `strips_rubber_vs_clay_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Leo tugs two strips then releases both. The brown strip is elastic latex while the gray strip is soft clay.

**Context2:** Leo tugs two strips then releases both. The gray strip is elastic latex while the brown strip is soft clay.

**Target1:** The brown strip returns to its original size.

**Target2:** The gray strip returns to its original size.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (brown ↔ gray) with explicit nouns querying the elastic strip.

### ER01f (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `rings_silicone_vs_dough_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Ana stretches two rings wide then releases. The purple ring is elastic silicone while the teal ring is bread dough.

**Context2:** Ana stretches two rings wide then releases. The teal ring is elastic silicone while the purple ring is bread dough.

**Target1:** The teal ring stays drawn out wide.

**Target2:** The purple ring stays drawn out wide.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (purple ↔ teal) querying the second-mentioned plastic dough ring.

### ER01g (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `strips_rubber_vs_clay_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_craft` | matched=`ER01e` | parent=`ER01e`)

**Context1:** Leo tugs two strips then releases both. The gray strip is soft clay while the brown strip is elastic latex.

**Context2:** Leo tugs two strips then releases both. The brown strip is soft clay while the gray strip is elastic latex.

**Target1:** The brown strip returns to its original size.

**Target2:** The gray strip returns to its original size.

Review: 20w / 20w; 8w / 8w. Strict mention-order twin of `ER01e`, preserving every word while naming the elastic strip second.

### ER01h (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `silicone_vs_dough_strip_stretch` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:8/7 | control=`context_voice` | context_voice=`passive` | setting=`household_everyday` | matched=`ER01a` | parent=`ER01a`)

**Context1:** A strip of elastic silicone is pulled outward and released by Maya.

**Context2:** A strip of soft dough is pulled outward and released by Maya.

**Target1:** The strip snaps back to its original length.

**Target2:** The strip stays stretched out and long.

Review: 12w / 12w; 8w / 7w. Matched passive-voice twin of `ER01a`, holding targets fixed.

### ER01i (skill=`elastic_recovery_and_shape_return` | sub=`stretch_and_snap_back` | `gym_loop_rubber_vs_clay_tug` | design=`material_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_playground` | matched=`ER01b` | parent=`ER01b`)

**Context1:** A gymnast stretches a springy rubber loop outward and releases it.

**Context2:** A gymnast stretches a pliable clay loop outward and releases it.

**Target1:** The loop shrinks back to size.

**Target2:** The loop stays drawn out wide.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `ER01b`, holding targets fixed.

### ER02a (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `bamboo_vs_wax_rod_flex` | design=`material_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Nora flexes a springy bamboo rod into an arc and releases it.

**Context2:** Nora flexes a soft wax rod into an arc and releases it.

**Target1:** The rod flips back straight.

**Target2:** The rod holds that curve.

Review: 12w / 12w; 5w / 5w. Outdoor baseline isolating flexural recovery of springy bamboo vs. soft wax.

### ER02b (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `silicone_mat_vs_foil_sheet_fold` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya folds a flexible silicone pastry mat half over and releases it.

**Context2:** Maya folds a thin aluminum foil sheet half over and releases it.

**Target1:** It unfolds flat right away.

**Target2:** It keeps a sharp crease.

Review: 12w / 12w; 5w / 5w. Everyday kitchen baseline contrasting flexible silicone liner recovery vs. aluminum foil creasing.

### ER02c (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `fiberglass_pole_vs_copper_tube_bow` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:4/6 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A camper bows a springy fiberglass tent pole aside and lets go.

**Context2:** A camper bows a soft copper tube aside and lets go.

**Target1:** It straightens out cleanly.

**Target2:** It stays curved out of line.

Review: 12w / 11w; 4w / 6w. Camp baseline contrasting springy fiberglass tent pole vs. soft copper tube.

### ER02d (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `plastic_vs_foil_card_curl` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/11, T:5/5 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Eli curls a flexible plastic card backward and lets go.

**Context2:** Eli curls a thin metal foil card backward and lets go.

**Target1:** The card flattens smooth again.

**Target2:** The card stays curled up.

Review: 10w / 11w; 5w / 5w. Recreation baseline contrasting flexible plastic card vs. thin foil card recovery.

### ER02e (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `flat_strips_plastic_vs_foil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:5/5 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Sam curves two strips sideways before freeing them. The crimson strip is springy plastic and the violet strip is foil.

**Context2:** Sam curves two strips sideways before freeing them. The violet strip is springy plastic and the crimson strip is foil.

**Target1:** The violet strip stays crooked.

**Target2:** The crimson strip stays crooked.

Review: 20w / 20w; 5w / 5w. Exact word-bag swap (crimson ↔ violet) querying the second-mentioned foil strip.

### ER02f (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `rods_bamboo_vs_copper_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Leo bows two kite spars then frees both. The tan spar is springy bamboo while the pink spar is copper.

**Context2:** Leo bows two kite spars then frees both. The pink spar is springy bamboo while the tan spar is copper.

**Target1:** Only the tan spar whips straight again.

**Target2:** Only the pink spar whips straight again.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (tan ↔ pink) querying the first-mentioned springy bamboo spar.

### ER02g (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `bamboo_vs_wax_rod_flex` | design=`material_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoors_nature` | matched=`ER02a` | parent=`ER02a`)

**Context1:** Nora flexes a springy bamboo rod into an arc and releases it.

**Context2:** Nora flexes a soft wax rod into an arc and releases it.

**Target1:** The rod straightens back smoothly.

**Target2:** The rod stays bent sideways.

Review: 12w / 12w; 5w / 5w. Matched target-synonym twin of `ER02a`, holding contexts fixed.

### ER02h (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `silicone_mat_vs_foil_sheet_fold` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/5 | control=`target_form` | target_form=`negated` | setting=`household_everyday` | matched=`ER02b` | parent=`ER02b`)

**Context1:** Maya folds a flexible silicone pastry mat half over and releases it.

**Context2:** Maya folds a thin aluminum foil sheet half over and releases it.

**Target1:** It does not stay creased.

**Target2:** It does not unfold flat.

Review: 12w / 12w; 5w / 5w. Matched negated-target twin of `ER02b` on negation-free contexts.

### ER02i (skill=`elastic_recovery_and_shape_return` | sub=`bend_and_flex_return` | `fiberglass_pole_vs_copper_tube_bow` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:4/6 | control=`tense` | tense=`past` | setting=`outdoors_nature` | matched=`ER02c` | parent=`ER02c`)

**Context1:** A camper bowed a springy fiberglass tent pole aside and let go.

**Context2:** A camper bowed a soft copper tube aside and let go.

**Target1:** It straightened out cleanly.

**Target2:** It stayed curved out of line.

Review: 12w / 11w; 4w / 6w. Matched past-tense twin of `ER02c`.

### ER03a (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `foam_sponge_vs_dough_thumb_press` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:5/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Eli presses a thumb deep into a springy foam sponge and lifts his hand.

**Context2:** Eli presses a thumb deep into a soft dough lump and lifts his hand.

**Target1:** The surface puffs back smooth.

**Target2:** The surface keeps a hollow dent.

Review: 14w / 14w; 5w / 6w. Kitchen baseline contrasting foam sponge re-expansion vs. soft dough retaining a dent.

### ER03b (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `gym_cushion_vs_sandbag_kneel` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:6/5 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Nora kneels heavily on a bouncy gym cushion and stands back up.

**Context2:** Nora kneels heavily on a loose sandbag and stands back up.

**Target1:** It rises back to full thickness.

**Target2:** It keeps deep hollow prints.

Review: 12w / 11w; 6w / 5w. Gym baseline contrasting bouncy cushion recovery vs. loose sandbag keeping knee prints.

### ER03c (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `rubber_mat_vs_wet_mud_step` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:5/6 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A hiker presses his boot onto a thick foam mat and lifts his foot.

**Context2:** A hiker presses his boot onto thick wet mud and lifts his foot.

**Target1:** It rebounds flat right away.

**Target2:** It keeps a deep boot print.

Review: 14w / 13w; 5w / 6w. Outdoor baseline contrasting thick rubber mat recovery vs. wet mud retaining a footprint.

### ER03d (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `sofa_pillow_vs_beanbag_press_passive` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:6/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A puffy foam sofa pillow is pressed down hard and let go.

**Context2:** A cloth beanbag cushion is pressed down hard and let go.

**Target1:** It swells back plump and round.

**Target2:** It stays squashed in a low heap.

Review: 12w / 11w; 6w / 7w. Passive household baseline contrasting foam pillow re-expansion vs. cloth beanbag staying squashed.

### ER03e (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `pads_foam_vs_dough_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Ana squishes two craft pads then releases. The maroon pad is bouncy foam while the navy pad is wet dough.

**Context2:** Ana squishes two craft pads then releases. The navy pad is bouncy foam while the maroon pad is wet dough.

**Target1:** The maroon pad swells back to full size.

**Target2:** The navy pad swells back to full size.

Review: 20w / 20w; 8w / 8w. Exact word-bag swap (maroon ↔ navy) querying the first-mentioned bouncy foam pad.

### ER03f (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `blocks_foam_vs_putty_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Maya pinches two blocks hard then releases. The striped block is elastic foam while the spotted block is soft putty.

**Context2:** Maya pinches two blocks hard then releases. The spotted block is elastic foam while the striped block is soft putty.

**Target1:** The spotted block keeps deep finger dents.

**Target2:** The striped block keeps deep finger dents.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (striped ↔ spotted) querying the second-mentioned soft putty block.

### ER03g (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `pads_foam_vs_dough_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`music_recreation` | matched=`ER03e` | parent=`ER03e`)

**Context1:** Ana squishes two craft pads then releases. The maroon pad is bouncy foam while the navy pad is wet dough.

**Context2:** Ana squishes two craft pads then releases. The navy pad is bouncy foam while the maroon pad is wet dough.

**Target1:** The navy pad stays flattened with dents.

**Target2:** The maroon pad stays flattened with dents.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER03e`, querying the inelastic dough pad instead.

### ER03h (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `foam_sponge_vs_dough_thumb_press` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_everyday` | matched=`ER03a` | parent=`ER03a`)

**Context1:** Eli pushes a thumb deep into a bouncy foam sponge and takes his hand away.

**Context2:** Eli pushes a thumb deep into a pliable dough wad and takes his hand away.

**Target1:** The surface puffs back smooth.

**Target2:** The surface keeps a hollow dent.

Review: 15w / 15w; 5w / 6w. Matched synonym-predicate twin of `ER03a`, holding targets fixed.

### ER03i (skill=`elastic_recovery_and_shape_return` | sub=`compression_and_re_expansion` | `rubber_mat_vs_wet_mud_step` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/13, T:7/6 | control=`target_form` | target_form=`negated` | setting=`outdoors_nature` | matched=`ER03c` | parent=`ER03c`)

**Context1:** A hiker presses his boot onto a thick foam mat and lifts his foot.

**Context2:** A hiker presses his boot onto thick wet mud and lifts his foot.

**Target1:** It does not keep a boot print.

**Target2:** It does not rebound flat again.

Review: 14w / 13w; 7w / 6w. Matched negated-target twin of `ER03c` on negation-free contexts.

### ER04a (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `craft_strip_bend_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:7/8 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Maya curves a craft strip into a hook and releases it. The strip whips straight right away.

**Context2:** Maya curves a craft strip into a hook and releases it. The strip stays crooked right there.

**Target1:** The strip is made of springy material.

**Target2:** The strip is made of soft molding material.

Review: 17w / 17w; 7w / 8w. Reverse diagnostic inferring springy vs. soft molding material from bend recovery.

### ER04b (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `floor_pad_step_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/17, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Eli steps off a thick floor pad after standing on it. The pad swells smooth immediately.

**Context2:** Eli steps off a thick floor pad after standing on it. The pad keeps twin heel dents.

**Target1:** The pad holds bouncy foam.

**Target2:** The pad holds packed sand.

Review: 16w / 17w; 5w / 5w. Reverse diagnostic inferring bouncy foam vs. packed sand from compression recovery.

### ER04c (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `camp_cord_stretch_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/15, T:5/5 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Tugged wide between two camp posts and released, a cord zips back to its resting length.

**Context2:** Tugged wide between two camp posts and released, a cord stays loose and drawn out.

**Target1:** The cord is elastic rubber.

**Target2:** The cord is soft wax.

Review: 16w / 15w; 5w / 5w. Object-first reverse diagnostic inferring elastic rubber vs. soft wax from stretch recovery.

### ER04d (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `grip_ring_squish_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:5/5 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Nora squishes a craft ring in her palm and opens her hand. It pops round again.

**Context2:** Nora squishes a craft ring in her palm and opens her hand. It stays pinched flat.

**Target1:** The ring is elastic silicone.

**Target2:** The ring is modeling clay.

Review: 16w / 16w; 5w / 5w. Reverse diagnostic inferring elastic silicone vs. modeling clay from squeeze recovery.

### ER04e (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `kitchen_pads_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:20/20, T:6/6 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Leo presses two kitchen pads and lifts off. The dotted pad puffs back thick while the plain pad stays dented.

**Context2:** Leo presses two kitchen pads and lifts off. The plain pad puffs back thick while the dotted pad stays dented.

**Target1:** The dotted pad is elastic foam.

**Target2:** The plain pad is elastic foam.

Review: 20w / 20w; 6w / 6w. Exact word-bag swap (dotted ↔ plain) reverse diagnostic inferring elastic foam.

### ER04f (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `rods_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Sam flexes two rods and releases both. The red rod whips straight while the blue rod stays curved.

**Context2:** Sam flexes two rods and releases both. The blue rod whips straight while the red rod stays curved.

**Target1:** The blue rod is soft wax.

**Target2:** The red rod is soft wax.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (red ↔ blue) reverse diagnostic querying the second-mentioned soft rod.

### ER04g (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `loops_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Ana tugs two loops wide before freeing them. The green loop shrinks tight while the yellow loop stays stretched.

**Context2:** Ana tugs two loops wide before freeing them. The yellow loop shrinks tight while the green loop stays stretched.

**Target1:** The green loop is made of elastic latex.

**Target2:** The yellow loop is made of elastic latex.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (green ↔ yellow) reverse diagnostic inferring elastic rubber.

### ER04h (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `rods_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`primary_first` | setting=`workshop_craft` | matched=`ER04f` | parent=`ER04f`)

**Context1:** Sam flexes two rods and releases both. The blue rod stays curved while the red rod whips straight.

**Context2:** Sam flexes two rods and releases both. The red rod stays curved while the blue rod whips straight.

**Target1:** The blue rod is soft wax.

**Target2:** The red rod is soft wax.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `ER04f`, preserving every word while naming the queried wax rod first.

### ER04i (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `craft_strip_bend_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`music_recreation` | matched=`ER04a` | parent=`ER04a`)

**Context1:** Maya curves a craft strip into a hook and releases it. The strip whips straight right away.

**Context2:** Maya curves a craft strip into a hook and releases it. The strip stays crooked right there.

**Target1:** The strip has an elastic makeup.

**Target2:** The strip has a soft pliable makeup.

Review: 17w / 17w; 6w / 7w. Matched target-synonym twin of `ER04a`, holding contexts fixed.

### ER04j (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `kitchen_pads_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`household_everyday` | matched=`ER04e` | parent=`ER04e`)

**Context1:** Leo presses two kitchen pads and lifts off. The dotted pad puffs back thick while the plain pad stays dented.

**Context2:** Leo presses two kitchen pads and lifts off. The plain pad puffs back thick while the dotted pad stays dented.

**Target1:** The plain pad is soft molding clay.

**Target2:** The dotted pad is soft molding clay.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER04e`, querying the dented pad instead.

### ER04k (skill=`elastic_recovery_and_shape_return` | sub=`reverse_elasticity_inference` | `floor_pad_step_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:16/17, T:5/5 | control=`tense` | tense=`past` | setting=`household_everyday` | matched=`ER04b` | parent=`ER04b`)

**Context1:** Eli stepped off a thick floor pad after standing on it. The pad swelled smooth immediately.

**Context2:** Eli stepped off a thick floor pad after standing on it. The pad kept twin heel dents.

**Target1:** The pad held bouncy foam.

**Target2:** The pad held packed sand.

Review: 16w / 17w; 5w / 5w. Matched past-tense twin of `ER04b`.

### ER05a (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `tree_branch_low_vs_high_flex` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Maya flexes a flexible tree branch low toward the grass and releases it.

**Context2:** Maya flexes a flexible tree branch high toward the sky and releases it.

**Target1:** The branch whips upward.

**Target2:** The branch whips downward.

Review: 13w / 13w; 4w / 4w. Outdoor baseline isolating opposite restoring direction without overlapping direction words.

### ER05b (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `diving_board_down_vs_up_push` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Eli pushes a flexible diving board tip toward the water and releases it.

**Context2:** Eli pushes a flexible diving board tip toward the roof and releases it.

**Target1:** The board kicks upward.

**Target2:** The board kicks downward.

Review: 13w / 13w; 4w / 4w. Poolside baseline testing upward vs. downward restoring recoil of a flexed diving board.

### ER05c (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `doorstop_coil_rear_vs_front_passive` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:4/4 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A coiled metal doorstop is pushed toward the rear wall and released.

**Context2:** A coiled metal doorstop is pushed toward the front door and released.

**Target1:** The doorstop springs forward.

**Target2:** The doorstop springs backward.

Review: 12w / 12w; 4w / 4w. Passive household baseline testing opposite restoring snap direction (rear/front ↔ forward/backward).

### ER05d (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `car_antenna_rear_vs_front_draw` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** Nora draws a flexible antenna tip toward the rear bumper and lets go.

**Context2:** Nora draws a flexible antenna tip toward the front hood and lets go.

**Target1:** The antenna whips forward.

**Target2:** The antenna whips backward.

Review: 13w / 13w; 4w / 4w. Garage baseline testing forward vs. backward elastic whip on an anchored antenna.

### ER05e (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `rulers_overhang_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Two flexible rulers overhang a bench. Leo flexes the white ruler downward and the black ruler upward before releasing.

**Context2:** Two flexible rulers overhang a bench. Leo flexes the black ruler downward and the white ruler upward before releasing.

**Target1:** The white ruler whips upward.

**Target2:** The black ruler whips upward.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (white ↔ black) where the wrong entity sits adjacent to 'upward' in context.

### ER05f (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `saplings_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`outdoors_nature`)

**Context1:** Two young saplings stand upright. Sam bends the brown sapling backward and the gray sapling forward before letting go.

**Context2:** Two young saplings stand upright. Sam bends the gray sapling backward and the brown sapling forward before letting go.

**Target1:** The gray sapling whips backward.

**Target2:** The brown sapling whips backward.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (brown ↔ gray) querying the second-mentioned sapling's opposite whip.

### ER05g (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `rulers_overhang_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_craft` | matched=`ER05e` | parent=`ER05e`)

**Context1:** Two flexible rulers overhang a bench. Leo flexes the black ruler upward and the white ruler downward before releasing.

**Context2:** Two flexible rulers overhang a bench. Leo flexes the white ruler upward and the black ruler downward before releasing.

**Target1:** The white ruler whips upward.

**Target2:** The black ruler whips upward.

Review: 19w / 19w; 5w / 5w. Strict mention-order twin of `ER05e`, preserving every word while naming the upward-whipping ruler second.

### ER05h (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `tree_branch_low_vs_high_flex` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:4/4 | control=`context_voice` | context_voice=`passive` | setting=`outdoors_nature` | matched=`ER05a` | parent=`ER05a`)

**Context1:** A flexible tree branch is flexed low toward the grass and released by Maya.

**Context2:** A flexible tree branch is flexed high toward the sky and released by Maya.

**Target1:** The branch whips upward.

**Target2:** The branch whips downward.

Review: 14w / 14w; 4w / 4w. Matched passive-voice twin of `ER05a`, holding targets fixed.

### ER05i (skill=`stored_elastic_energy_and_recoil` | sub=`restoring_direction_vs_displacement` | `diving_board_down_vs_up_push` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_playground` | matched=`ER05b` | parent=`ER05b`)

**Context1:** Eli presses a bendy diving board end toward the pool and frees it.

**Context2:** Eli presses a bendy diving board end toward the ceiling and frees it.

**Target1:** The board kicks upward.

**Target2:** The board kicks downward.

Review: 13w / 13w; 4w / 4w. Matched synonym-predicate twin of `ER05b`, holding targets fixed.

### ER06a (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `archery_bowstring_far_vs_barely` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Nora draws an archery bowstring far back behind the grip and releases the arrow.

**Context2:** Nora draws an archery bowstring barely back behind the grip and releases the arrow.

**Target1:** The arrow shoots swiftly across the field.

**Target2:** The arrow drops weakly near her feet.

Review: 14w / 14w; 7w / 7w. Archery baseline contrasting deep bowstring draw vs. minimal draw.

### ER06b (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `slingshot_pocket_far_vs_barely` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Leo stretches a toy slingshot pocket deep back and frees a pebble.

**Context2:** Leo stretches a toy slingshot pocket slightly back and frees a pebble.

**Target1:** The pebble sails clear across the yard.

**Target2:** The pebble lands right near his toes.

Review: 12w / 12w; 7w / 7w. Slingshot baseline (1/2 slingshot cap) contrasting deep vs. slight elastic stretch.

### ER06c (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `clamped_ruler_coin_launch_extent` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:5/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A clamped flexible ruler holds a coin and flexes deep down before release.

**Context2:** A clamped flexible ruler holds a coin and flexes slightly down before release.

**Target1:** The coin soars high overhead.

**Target2:** The coin makes a tiny low hop.

Review: 13w / 13w; 5w / 7w. Object-first household baseline contrasting deep vs. slight ruler flex launching a coin.

### ER06d (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `plunger_pin_launcher_compression` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** Ana compresses a coiled marble launcher completely inward and frees the knob.

**Context2:** Ana compresses a coiled marble launcher barely inward and frees the knob.

**Target1:** The marble zooms swiftly down the chute.

**Target2:** The marble rolls gently past the gate.

Review: 12w / 12w; 7w / 7w. Workshop baseline testing full vs. slight compression on a coiled marble launcher.

### ER06e (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `clamped_spoons_cork_launch_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Two clamped spoons hold corks. The striped spoon is pressed deep and the spotted spoon slightly before release.

**Context2:** Two clamped spoons hold corks. The spotted spoon is pressed deep and the striped spoon slightly before release.

**Target1:** The striped spoon flings its cork farther.

**Target2:** The spotted spoon flings its cork farther.

Review: 18w / 18w; 7w / 7w. Passive exact word-bag swap (striped ↔ spotted) with explicit nouns querying launch distance.

### ER06f (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `camp_bands_pebble_launch_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`outdoors_nature`)

**Context1:** Maya hooks pebbles to two camp bands. She stretches the purple band slightly and the teal band far before release.

**Context2:** Maya hooks pebbles to two camp bands. She stretches the teal band slightly and the purple band far before release.

**Target1:** The teal band launches its pebble faster.

**Target2:** The purple band launches its pebble faster.

Review: 20w / 20w; 7w / 7w. Exact word-bag swap (purple ↔ teal) querying the second-mentioned farther-stretched band.

### ER06g (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `archery_bowstring_far_vs_barely` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`sports_playground` | matched=`ER06a` | parent=`ER06a`)

**Context1:** Nora draws an archery bowstring far back behind the grip and releases the arrow.

**Context2:** Nora draws an archery bowstring barely back behind the grip and releases the arrow.

**Target1:** The arrow flies fast a long distance.

**Target2:** The arrow falls feebly right nearby.

Review: 14w / 14w; 7w / 6w. Matched target-synonym twin of `ER06a`, holding contexts fixed.

### ER06h (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `slingshot_pocket_far_vs_barely` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:6/8 | control=`target_form` | target_form=`negated` | setting=`music_recreation` | matched=`ER06b` | parent=`ER06b`)

**Context1:** Leo stretches a toy slingshot pocket deep back and frees a pebble.

**Context2:** Leo stretches a toy slingshot pocket slightly back and frees a pebble.

**Target1:** The pebble does not drop nearby.

**Target2:** The pebble does not fly across the yard.

Review: 12w / 12w; 6w / 8w. Matched negated-target twin of `ER06b` on negation-free contexts.

### ER06i (skill=`stored_elastic_energy_and_recoil` | sub=`deformation_amount_and_launch_strength` | `plunger_pin_launcher_compression` | design=`extent_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | control=`tense` | tense=`past` | setting=`workshop_craft` | matched=`ER06d` | parent=`ER06d`)

**Context1:** Ana compressed a coiled marble launcher completely inward and freed the knob.

**Context2:** Ana compressed a coiled marble launcher barely inward and freed the knob.

**Target1:** The marble zoomed swiftly down the chute.

**Target2:** The marble rolled gently past the gate.

Review: 12w / 12w; 7w / 7w. Matched past-tense twin of `ER06d`.

### ER07a (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `guitar_string_taut_vs_floppy_passive` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** A stiff taut guitar string is plucked sideways and released.

**Context2:** A loose floppy guitar string is plucked sideways and released.

**Target1:** The string whips back sharply.

**Target2:** The string wobbles back sluggishly.

Review: 10w / 10w; 5w / 5w. Passive music baseline isolating string tension on recoil speed.

### ER07b (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `bowstring_stiff_vs_weak_draw` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/5 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Eli draws a heavy stiff bow back to his cheek and frees the arrow.

**Context2:** Eli draws a soft flimsy bow back to his cheek and frees the arrow.

**Target1:** The arrow rockets down the range.

**Target2:** The arrow lobs out slowly.

Review: 14w / 14w; 6w / 5w. Archery stiffness baseline holding draw length fixed.

### ER07c (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `metal_vs_flimsy_blade_press` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:5/5 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** Sam bends the tip of a thick, stiff steel strip down a finger's width and lets go.

**Context2:** Sam bends the tip of a thin, flexible plastic strip down a finger's width and lets go.

**Target1:** The strip snaps up forcefully.

**Target2:** The strip lifts back gently.

Review: 17w / 17w; 5w / 5w. Both strips bend by the same distance before release. Parent for `ER07i`.

### ER07d (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `hammock_cord_taut_vs_loose_slip` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/5 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Stretched equally far aside, a thick stiff camp cord slips off its tree hook.

**Context2:** Stretched equally far aside, a thin weak camp cord slips off its tree hook.

**Target1:** The cord recoils with a brisk crack.

**Target2:** The cord drifts back softly.

Review: 14w / 14w; 7w / 5w. Outdoor baseline holding stretch distance fixed while varying cord stiffness.

### ER07e (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `bungee_cords_stiffness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Ana extends two cords equally far and releases. The dotted cord is stiff while the plain cord is floppy.

**Context2:** Ana extends two cords equally far and releases. The plain cord is stiff while the dotted cord is floppy.

**Target1:** The dotted cord beats the plain one back.

**Target2:** The plain cord beats the dotted one back.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (dotted ↔ plain) querying the stiffer faster-recoiling cord.

### ER07f (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `diving_boards_stiffness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:6/6 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Two diving boards flex equally. The tan board is soft and flimsy while the pink board is thick and stiff.

**Context2:** Two diving boards flex equally. The pink board is soft and flimsy while the tan board is thick and stiff.

**Target1:** The pink board kicks upward harder.

**Target2:** The tan board kicks upward harder.

Review: 20w / 20w; 6w / 6w. Object-first exact word-bag swap (tan ↔ pink) querying the second-mentioned stiffer board.

### ER07g (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `diving_boards_stiffness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`sports_playground` | matched=`ER07f` | parent=`ER07f`)

**Context1:** Two diving boards flex equally. The tan board is soft and flimsy while the pink board is thick and stiff.

**Context2:** Two diving boards flex equally. The pink board is soft and flimsy while the tan board is thick and stiff.

**Target1:** The tan board lifts upward more weakly.

**Target2:** The pink board lifts upward more weakly.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER07f`, querying the softer weaker board instead.

### ER07h (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `bowstring_stiff_vs_weak_draw` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_playground` | matched=`ER07b` | parent=`ER07b`)

**Context1:** Eli pulls a rigid tight bow back to his cheek and releases the arrow.

**Context2:** Eli pulls a weak limp bow back to his cheek and releases the arrow.

**Target1:** The arrow rockets down the range.

**Target2:** The arrow lobs out slowly.

Review: 14w / 14w; 6w / 5w. Matched synonym-predicate twin of `ER07b`, holding targets fixed.

### ER07i (skill=`stored_elastic_energy_and_recoil` | sub=`stiffness_and_tension_strength` | `metal_vs_flimsy_blade_press` | design=`stiffness_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/17, T:7/7 | control=`target_form` | target_form=`negated` | setting=`workshop_craft` | matched=`ER07c` | parent=`ER07c`)

**Context1:** Sam bends the tip of a thick, stiff steel strip down a finger's width and lets go.

**Context2:** Sam bends the tip of a thin, flexible plastic strip down a finger's width and lets go.

**Target1:** The strip does not rise back gently.

**Target2:** The strip does not snap up hard.

Review: 17w / 17w; 7w / 7w. Negated targets for `ER07c` with the same deflection in both contexts.

### ER08a (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `clamped_ruler_cork_reverse` | design=`outcome_swap__extent_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:7/7 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** Leo releases a clamped flexible ruler under a light cork. The cork sails far across the workshop.

**Context2:** Leo releases a clamped flexible ruler under a light cork. The cork barely hops off the table.

**Target1:** Leo had pressed the ruler down deeply.

**Target2:** Leo had pressed the ruler down slightly.

Review: 17w / 17w; 7w / 7w. Reverse diagnostic inferring deep vs. slight ruler flex from cork launch distance.

### ER08b (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `foam_dart_launcher_reverse` | design=`outcome_swap__extent_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/15, T:7/7 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Maya frees a foam dart from a stretchy launcher. It zips across the gym.

**Context2:** Maya frees a foam dart from a stretchy launcher. It flops right by her shoe.

**Target1:** She drew the band far back first.

**Target2:** She drew the band barely back first.

Review: 14w / 15w; 7w / 7w. Reverse diagnostic inferring draw distance from foam dart travel.

### ER08c (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `violin_string_tension_reverse` | design=`outcome_swap__stiffness_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/12, T:6/6 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Plucked sideways and freed, a violin string whips back in a crisp blur.

**Context2:** Plucked sideways and freed, a violin string wobbles sluggishly side to side.

**Target1:** The string is stretched tightly taut.

**Target2:** The string is hanging quite loose.

Review: 13w / 12w; 6w / 6w. Object-first reverse diagnostic inferring string tension from recoil sharpness.

### ER08d (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `shelf_strip_direction_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Nora lets go of a flexible strip clamped to a shelf. Its tip flicks straight up.

**Context2:** Nora lets go of a flexible strip clamped to a shelf. Its tip flicks straight down.

**Target1:** Nora bent the tip low first.

**Target2:** Nora bent the tip high first.

Review: 16w / 16w; 6w / 6w. Reverse diagnostic inferring initial displacement direction from opposite restoring flick.

### ER08e (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `garden_stakes_direction_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`outdoors_nature`)

**Context1:** Nora frees two flexible garden stakes. The red stake whips forward while the blue stake whips backward.

**Context2:** Nora frees two flexible garden stakes. The blue stake whips forward while the red stake whips backward.

**Target1:** Nora bent the red stake backward first.

**Target2:** Nora bent the blue stake backward first.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (red ↔ blue) reverse diagnostic testing opposite displacement-to-whip mapping.

### ER08f (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `bows_cork_extent_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Eli launches two darts from matching bows. The maroon dart drops close while the navy dart sails far.

**Context2:** Eli launches two darts from matching bows. The navy dart drops close while the maroon dart sails far.

**Target1:** Eli drew the navy bowstring farther back.

**Target2:** Eli drew the maroon bowstring farther back.

Review: 18w / 18w; 7w / 7w. Exact word-bag swap (maroon ↔ navy) reverse diagnostic querying the second-mentioned farther-drawn bow.

### ER08g (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `clamped_blades_stiffness_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Two clamped blades flex equally then release. The green blade whips back hard while the yellow blade lifts slowly.

**Context2:** Two clamped blades flex equally then release. The yellow blade whips back hard while the green blade lifts slowly.

**Target1:** The green blade is much stiffer.

**Target2:** The yellow blade is much stiffer.

Review: 19w / 19w; 6w / 6w. Object-first exact word-bag swap (green ↔ yellow) reverse diagnostic inferring stiffness.

### ER08h (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `bows_cork_extent_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`primary_first` | setting=`sports_playground` | matched=`ER08f` | parent=`ER08f`)

**Context1:** Eli launches two darts from matching bows. The navy dart sails far while the maroon dart drops close.

**Context2:** Eli launches two darts from matching bows. The maroon dart sails far while the navy dart drops close.

**Target1:** Eli drew the navy bowstring farther back.

**Target2:** Eli drew the maroon bowstring farther back.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `ER08f`, preserving every word while naming the farther-drawn bow first.

### ER08i (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `violin_string_tension_reverse` | design=`outcome_swap__stiffness_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/12, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`music_recreation` | matched=`ER08c` | parent=`ER08c`)

**Context1:** Plucked sideways and freed, a violin string whips back in a crisp blur.

**Context2:** Plucked sideways and freed, a violin string wobbles sluggishly side to side.

**Target1:** The string holds strong high tension.

**Target2:** The string sits completely slack.

Review: 13w / 12w; 6w / 5w. Matched target-synonym twin of `ER08c`, holding contexts fixed.

### ER08j (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `garden_stakes_direction_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`outdoors_nature` | matched=`ER08e` | parent=`ER08e`)

**Context1:** Nora frees two flexible garden stakes. The red stake whips forward while the blue stake whips backward.

**Context2:** Nora frees two flexible garden stakes. The blue stake whips forward while the red stake whips backward.

**Target1:** Nora bent the blue stake forward first.

**Target2:** Nora bent the red stake forward first.

Review: 17w / 17w; 7w / 7w. Matched converse-polarity twin of `ER08e`, querying the forward-bent stake instead.

### ER08k (skill=`stored_elastic_energy_and_recoil` | sub=`reverse_stored_stretch_inference` | `shelf_strip_direction_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:7/7 | control=`tense` | tense=`past` | setting=`household_everyday` | matched=`ER08d` | parent=`ER08d`)

**Context1:** Nora let go of a flexible strip clamped to a shelf. Its tip flicked straight up.

**Context2:** Nora let go of a flexible strip clamped to a shelf. Its tip flicked straight down.

**Target1:** Nora had bent the tip low first.

**Target2:** Nora had bent the tip high first.

Review: 16w / 16w; 7w / 7w. Matched past-tense twin of `ER08d`.

### ER09a (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `basketball_inflated_vs_deflated_drop` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:7/7 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** A firm inflated basketball drops onto a smooth gym floor.

**Context2:** A flat deflated basketball drops onto a smooth gym floor.

**Target1:** The basketball springs high into the air.

**Target2:** The basketball lands with a dull thud.

Review: 10w / 10w; 7w / 7w. Object-first sports baseline (1/2 ball cap) contrasting inflated vs. deflated rebound.

### ER09b (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `glass_marble_vs_dough_tile_drop` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Leo drops a solid glass marble from his hand onto kitchen tile.

**Context2:** Leo drops a soft dough slab from his hand onto kitchen tile.

**Target1:** It leaps briskly back upward.

**Target2:** It flattens still on the floor.

Review: 12w / 12w; 5w / 6w. Kitchen baseline contrasting hard elastic glass marble rebound vs. soft dough landing flat.

### ER09c (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `nylon_puck_vs_beanbag_stage_drop` | design=`material_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/10, T:6/7 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Dropped onto a stage floor, a hard nylon puck strikes flat.

**Context2:** Dropped onto a stage floor, a cloth beanbag strikes flat.

**Target1:** It kicks high off the wood.

**Target2:** It settles still right where it hits.

Review: 11w / 10w; 6w / 7w. Stage baseline contrasting hard nylon puck rebound vs. cloth beanbag settling still.

### ER09d (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `bike_tube_pumped_vs_flat_drop` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/11, T:7/6 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Sam drops a pumped bicycle inner tube onto a stone path.

**Context2:** Sam drops an empty limp inner tube onto a stone path.

**Target1:** The tube hops high off the stones.

**Target2:** The tube flops down without rising.

Review: 11w / 11w; 7w / 6w. Outdoor baseline contrasting pumped vs. limp bicycle tube rebound.

### ER09e (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `pucks_rubber_vs_clay_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Maya drops two pucks onto stone. The green puck is bouncy rubber while the yellow puck is wet clay.

**Context2:** Maya drops two pucks onto stone. The yellow puck is bouncy rubber while the green puck is wet clay.

**Target1:** The yellow puck lands flat with no hop.

**Target2:** The green puck lands flat with no hop.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (green ↔ yellow) querying the second-mentioned inelastic clay puck.

### ER09f (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `spheres_steel_vs_putty_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Two small spheres drop onto concrete. The crimson sphere is hard steel while the violet sphere is soft putty.

**Context2:** Two small spheres drop onto concrete. The violet sphere is hard steel while the crimson sphere is soft putty.

**Target1:** The crimson sphere leaps high upward.

**Target2:** The violet sphere leaps high upward.

Review: 19w / 19w; 6w / 6w. Object-first exact word-bag swap (crimson ↔ violet) contrasting steel vs. soft putty rebound.

### ER09g (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `spheres_steel_vs_putty_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`sports_playground` | matched=`ER09f` | parent=`ER09f`)

**Context1:** Two small spheres drop onto concrete. The violet sphere is soft putty while the crimson sphere is hard steel.

**Context2:** Two small spheres drop onto concrete. The crimson sphere is soft putty while the violet sphere is hard steel.

**Target1:** The crimson sphere leaps high upward.

**Target2:** The violet sphere leaps high upward.

Review: 19w / 19w; 6w / 6w. Strict mention-order twin of `ER09f`, preserving every word while naming the bouncing steel sphere second.

### ER09h (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `bike_tube_pumped_vs_flat_drop` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/6 | control=`context_voice` | context_voice=`passive` | setting=`outdoors_nature` | matched=`ER09d` | parent=`ER09d`)

**Context1:** A pumped bicycle inner tube is dropped onto a stone path by Sam.

**Context2:** An empty limp inner tube is dropped onto a stone path by Sam.

**Target1:** The tube hops high off the stones.

**Target2:** The tube flops down without rising.

Review: 13w / 13w; 7w / 6w. Matched passive-voice twin of `ER09d`, holding targets fixed.

### ER09i (skill=`elastic_rebound_and_bouncing` | sub=`bouncy_vs_dead_object_rebound` | `basketball_inflated_vs_deflated_drop` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/10, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`sports_playground` | matched=`ER09a` | parent=`ER09a`)

**Context1:** A tightly pumped basketball falls onto a smooth gym floor.

**Context2:** A soft empty basketball falls onto a smooth gym floor.

**Target1:** The basketball springs high into the air.

**Target2:** The basketball lands with a dull thud.

Review: 10w / 10w; 7w / 7w. Matched synonym-predicate twin of `ER09a`, holding targets fixed.

### ER10a (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `rubber_puck_granite_vs_mud_drop` | design=`surface_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:5/7 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A solid rubber puck drops from waist height onto a flat granite slab.

**Context2:** A solid rubber puck drops from waist height onto a thick mud patch.

**Target1:** The puck kicks sharply upward.

**Target2:** The puck sinks in with no hop.

Review: 13w / 13w; 5w / 7w. Object-first outdoor baseline contrasting hard granite vs. absorbing mud.

### ER10b (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `wooden_bead_trampoline_vs_towels` | design=`surface_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/11, T:5/6 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Ana drops a wooden bead onto a taut trampoline mat.

**Context2:** Ana drops a wooden bead onto a loose pile of towels.

**Target1:** The bead shoots cleanly upward.

**Target2:** The bead stays nestled down inside.

Review: 10w / 11w; 5w / 6w. Sports baseline (1/2 trampoline cap) contrasting taut elastic mat vs. loose towels.

### ER10c (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `steel_bearing_tile_vs_pillow` | design=`surface_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A steel bearing slips off a table onto hard tile flooring.

**Context2:** A steel bearing slips off a table onto a thick down pillow.

**Target1:** It pops briskly back upward.

**Target2:** It settles quietly without rising.

Review: 11w / 12w; 5w / 5w. Object-first household baseline contrasting hard tile vs. soft down pillow.

### ER10d (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `hockey_puck_pavement_vs_sand_passive` | design=`surface_swap__concept_swap` | dir=`forward` | review=`B` | words=C:9/11, T:6/7 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A firm hockey puck is dropped onto solid pavement.

**Context2:** A firm hockey puck is dropped onto deep dry beach sand.

**Target1:** The puck jumps crisply off impact.

**Target2:** The puck thuds flat and stays down.

Review: 9w / 11w; 6w / 7w. Passive outdoor baseline contrasting packed pavement vs. deep dry sand.

### ER10e (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `drumheads_taut_vs_slack_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Matching marbles drop onto two drums. The white drumhead is pulled taut while the black drumhead hangs slack.

**Context2:** Matching marbles drop onto two drums. The black drumhead is pulled taut while the white drumhead hangs slack.

**Target1:** The marble on the white drumhead leaps higher.

**Target2:** The marble on the black drumhead leaps higher.

Review: 18w / 18w; 8w / 8w. Object-first exact word-bag swap (white ↔ black) contrasting taut vs. slack drumhead.

### ER10f (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `tennis_rackets_tight_vs_loose_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Marbles drop onto two rackets. The brown racket has taut strings while the gray racket's strings sag around the marble.

**Context2:** Marbles drop onto two rackets. The gray racket has taut strings while the brown racket's strings sag around the marble.

**Target1:** The marble on the gray racket barely hops.

**Target2:** The marble on the brown racket barely hops.

Review: 20w / 20w; 8w / 8w. The sagging strings cradle the marble. Query the second racket in both contexts.

### ER10g (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `rubber_puck_granite_vs_mud_drop` | design=`surface_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoors_nature` | matched=`ER10a` | parent=`ER10a`)

**Context1:** A solid rubber puck drops from waist height onto a flat granite slab.

**Context2:** A solid rubber puck drops from waist height onto a thick mud patch.

**Target1:** The puck springs cleanly back up.

**Target2:** The puck settles still without bouncing.

Review: 13w / 13w; 6w / 6w. Matched target-synonym twin of `ER10a`, holding contexts fixed.

### ER10h (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `wooden_bead_trampoline_vs_towels` | design=`surface_swap__concept_swap` | dir=`forward` | review=`A` | words=C:10/11, T:7/7 | control=`target_form` | target_form=`negated` | setting=`sports_playground` | matched=`ER10b` | parent=`ER10b`)

**Context1:** Ana drops a wooden bead onto a taut trampoline mat.

**Context2:** Ana drops a wooden bead onto a loose pile of towels.

**Target1:** The bead does not stay nestled down.

**Target2:** The bead does not shoot back upward.

Review: 10w / 11w; 7w / 7w. Matched negated-target twin of `ER10b` on negation-free contexts.

### ER10i (skill=`elastic_rebound_and_bouncing` | sub=`rebound_surface_elasticity_and_damping` | `steel_bearing_tile_vs_pillow` | design=`surface_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/12, T:5/5 | control=`tense` | tense=`past` | setting=`household_everyday` | matched=`ER10c` | parent=`ER10c`)

**Context1:** A steel bearing slipped off a table onto hard tile flooring.

**Context2:** A steel bearing slipped off a table onto a thick down pillow.

**Target1:** It popped briskly back upward.

**Target2:** It settled quietly without rising.

Review: 11w / 12w; 5w / 5w. Matched past-tense twin of `ER10c`.

### ER11a (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `silicone_cube_high_vs_low_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:8/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Nora lets a firm silicone cube fall onto tile from high above her head.

**Context2:** Nora lets a firm silicone cube fall onto tile from just above the floor.

**Target1:** The cube springs up in a tall leap.

**Target2:** The cube makes a tiny low hop.

Review: 14w / 14w; 8w / 7w. Household baseline isolating drop height effect on rebound height.

### ER11b (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `steel_bearing_anvil_height_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/6 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** A steel bearing falls onto an iron anvil from a high shelf.

**Context2:** A steel bearing falls onto an iron anvil from a low edge.

**Target1:** It rockets far up into the air.

**Target2:** It lifts only a small bit.

Review: 12w / 12w; 7w / 6w. Object-first workshop baseline contrasting high shelf vs. low edge rebound.

### ER11c (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `soccer_ball_bleacher_vs_step_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Eli drops a pumped soccer ball onto concrete from the top bleacher.

**Context2:** Eli drops a pumped soccer ball onto concrete from the bottom step.

**Target1:** The ball surges high overhead.

**Target2:** The ball makes a modest hop.

Review: 12w / 12w; 5w / 6w. Sports baseline (2/2 ball cap) contrasting top bleacher vs. bottom step drop height.

### ER11d (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `glass_marble_first_vs_later_bounce` | design=`stage_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/17, T:4/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** A glass marble falls from a high ledge onto stone. It strikes for the first time.

**Context2:** A glass marble falls from a high ledge onto stone. It has already bounced many times alone.

**Target1:** It springs high upward.

**Target2:** It barely lifts off the ground.

Review: 16w / 17w; 4w / 6w. Sequential two-sentence baseline contrasting first impact vs. faded later bounce.

### ER11e (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `rubber_discs_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Two bouncy discs fall on stage. The purple disc drops from a loft and the teal disc from a stool.

**Context2:** Two bouncy discs fall on stage. The teal disc drops from a loft and the purple disc from a stool.

**Target1:** The purple disc reaches a much taller rebound.

**Target2:** The teal disc reaches a much taller rebound.

Review: 20w / 20w; 8w / 8w. Object-first exact word-bag swap (purple ↔ teal) contrasting loft vs. stool drop height.

### ER11f (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `wooden_beads_drum_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Two beads drop onto a drum. The tan bead falls from overhead while the pink bead falls from knee height.

**Context2:** Two beads drop onto a drum. The pink bead falls from overhead while the tan bead falls from knee height.

**Target1:** The pink bead makes a lower hop.

**Target2:** The tan bead makes a lower hop.

Review: 20w / 20w; 7w / 7w. Object-first exact word-bag swap (tan ↔ pink) querying the second-mentioned lower drop.

### ER11g (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `wooden_beads_drum_height_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`music_recreation` | matched=`ER11f` | parent=`ER11f`)

**Context1:** Two beads drop onto a drum. The tan bead falls from overhead while the pink bead falls from knee height.

**Context2:** Two beads drop onto a drum. The pink bead falls from overhead while the tan bead falls from knee height.

**Target1:** The tan bead makes a taller rebound.

**Target2:** The pink bead makes a taller rebound.

Review: 20w / 20w; 7w / 7w. Matched converse-polarity twin of `ER11f`, querying the higher-dropped bead instead.

### ER11h (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `silicone_cube_high_vs_low_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`A` | words=C:13/13, T:8/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household_everyday` | matched=`ER11a` | parent=`ER11a`)

**Context1:** Nora releases a bouncy silicone cube over tile from way above her shoulders.

**Context2:** Nora releases a bouncy silicone cube over tile from barely above the ground.

**Target1:** The cube springs up in a tall leap.

**Target2:** The cube makes a tiny low hop.

Review: 13w / 13w; 8w / 7w. Matched synonym-predicate twin of `ER11a`, holding targets fixed.

### ER11i (skill=`elastic_rebound_and_bouncing` | sub=`drop_height_and_bounce_decay` | `soccer_ball_bleacher_vs_step_drop` | design=`height_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:8/7 | control=`target_form` | target_form=`negated` | setting=`sports_playground` | matched=`ER11c` | parent=`ER11c`)

**Context1:** Eli drops a pumped soccer ball onto concrete from the top bleacher.

**Context2:** Eli drops a pumped soccer ball onto concrete from the bottom step.

**Target1:** The ball does not make a tiny hop.

**Target2:** The ball does not surge high overhead.

Review: 12w / 12w; 8w / 7w. Matched negated-target twin of `ER11c` on negation-free contexts.

### ER12a (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `rubber_toy_stone_vs_mud_reverse` | design=`outcome_swap__surface_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A bouncy rubber toy falls off a porch rail and springs high upward.

**Context2:** A bouncy rubber toy falls off a porch rail and sinks flat on impact.

**Target1:** The toy struck hard stone.

**Target2:** The toy struck deep mud.

Review: 13w / 14w; 5w / 5w. Object-first reverse diagnostic inferring stone vs. mud landing surface.

### ER12b (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `bike_tire_inflation_reverse` | design=`outcome_swap__state_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/14, T:7/5 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Maya drops a bike tire onto asphalt. It springs briskly back to her waist.

**Context2:** Maya drops a bike tire onto asphalt. It lands limply with a dull thud.

**Target1:** The tire is pumped firm with air.

**Target2:** The tire is completely flat.

Review: 14w / 14w; 7w / 5w. Reverse diagnostic inferring tire inflation state from rebound vs. dull thud.

### ER12c (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `steel_bearing_height_reverse` | design=`outcome_swap__height_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/13, T:7/7 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** A steel bearing falls onto a concrete floor and shoots up past waist level.

**Context2:** A steel bearing falls onto a concrete floor and barely clears the floor.

**Target1:** The bearing dropped from a tall shelf.

**Target2:** The bearing dropped from a low ledge.

Review: 14w / 13w; 7w / 7w. Object-first reverse diagnostic inferring tall vs. low drop height from rebound.

### ER12d (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `marble_drum_tension_reverse` | design=`outcome_swap__surface_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:12/14, T:5/6 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** A wooden marble falls onto a drum and leaps cleanly back up.

**Context2:** A wooden marble falls onto a drum and settles still right where it hits.

**Target1:** The drumhead is stretched tight.

**Target2:** The drumhead hangs loose and slack.

Review: 12w / 14w; 5w / 6w. Object-first reverse diagnostic inferring taut vs. slack drumhead from marble rebound.

### ER12e (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `inner_tubes_inflation_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Two inner tubes drop onto concrete. The brown tube springs high while the gray tube flops limply immediately.

**Context2:** Two inner tubes drop onto concrete. The gray tube springs high while the brown tube flops limply immediately.

**Target1:** The gray tube is out of air.

**Target2:** The brown tube is out of air.

Review: 18w / 18w; 7w / 7w. Object-first exact word-bag swap (brown ↔ gray) reverse diagnostic querying the deflated tube.

### ER12f (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `pucks_material_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Two small pucks drop onto kitchen tile. The striped puck leaps up sharply while the spotted puck flattens still.

**Context2:** Two small pucks drop onto kitchen tile. The spotted puck leaps up sharply while the striped puck flattens still.

**Target1:** The striped puck is firm rubber.

**Target2:** The spotted puck is firm rubber.

Review: 19w / 19w; 6w / 6w. Object-first exact word-bag swap (striped ↔ spotted) reverse diagnostic inferring firm rubber.

### ER12g (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `marbles_height_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`outdoors_nature`)

**Context1:** Two matching marbles drop onto flat stone. The maroon marble springs overhead while the navy marble barely hops.

**Context2:** Two matching marbles drop onto flat stone. The navy marble springs overhead while the maroon marble barely hops.

**Target1:** The navy marble fell from lower down.

**Target2:** The maroon marble fell from lower down.

Review: 18w / 18w; 7w / 7w. Object-first exact word-bag swap (maroon ↔ navy) reverse diagnostic querying the lower drop.

### ER12h (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `inner_tubes_inflation_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`primary_first` | setting=`sports_playground` | matched=`ER12e` | parent=`ER12e`)

**Context1:** Two inner tubes drop onto concrete. The gray tube flops limply immediately while the brown tube springs high.

**Context2:** Two inner tubes drop onto concrete. The brown tube flops limply immediately while the gray tube springs high.

**Target1:** The gray tube is out of air.

**Target2:** The brown tube is out of air.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `ER12e`, preserving every word while naming the deflated tube first.

### ER12i (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `rubber_toy_stone_vs_mud_reverse` | design=`outcome_swap__surface_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:13/14, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`outdoors_nature` | matched=`ER12a` | parent=`ER12a`)

**Context1:** A bouncy rubber toy falls off a porch rail and springs high upward.

**Context2:** A bouncy rubber toy falls off a porch rail and sinks flat on impact.

**Target1:** It landed on solid rock.

**Target2:** It landed in soft wet soil.

Review: 13w / 14w; 5w / 6w. Matched target-synonym twin of `ER12a`, holding contexts fixed.

### ER12j (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `pucks_material_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`household_everyday` | matched=`ER12f` | parent=`ER12f`)

**Context1:** Two small pucks drop onto kitchen tile. The striped puck leaps up sharply while the spotted puck flattens still.

**Context2:** Two small pucks drop onto kitchen tile. The spotted puck leaps up sharply while the striped puck flattens still.

**Target1:** The spotted puck is soft dough.

**Target2:** The striped puck is soft dough.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity twin of `ER12f`, querying the non-bouncing puck instead.

### ER12k (skill=`elastic_rebound_and_bouncing` | sub=`reverse_rebound_inference` | `steel_bearing_height_reverse` | design=`outcome_swap__height_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:14/13, T:8/8 | control=`tense` | tense=`past` | setting=`workshop_craft` | matched=`ER12c` | parent=`ER12c`)

**Context1:** A steel bearing fell onto a concrete floor and shot up past waist level.

**Context2:** A steel bearing fell onto a concrete floor and barely cleared the floor.

**Target1:** The bearing had dropped from a tall shelf.

**Target2:** The bearing had dropped from a low ledge.

Review: 14w / 13w; 8w / 8w. Matched past-tense twin of `ER12c`.

### ER13a (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `playground_swing_rear_vs_front_passive` | design=`direction_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** An empty playground swing is drawn far to the rear and released.

**Context2:** An empty playground swing is drawn far to the front and released.

**Target1:** The swing glides forward through center.

**Target2:** The swing glides backward through center.

Review: 12w / 12w; 6w / 6w. Passive playground baseline testing opposite restoring swing direction (rear/front ↔ forward/backward).

### ER13b (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `camp_lantern_peak_vs_bottom_arc` | design=`stage_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:6/6 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A hanging camp lantern swings up to its highest turning peak.

**Context2:** A hanging camp lantern sweeps through the very bottom of its arc.

**Target1:** The lantern pauses and reverses direction.

**Target2:** The lantern moves fastest past center.

Review: 11w / 12w; 6w / 6w. Object-first outdoor baseline contrasting turning-peak reversal vs. bottom-of-arc peak speed.

### ER13c (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `hallway_lamp_rear_vs_front_tilt` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Maya tilts a hanging hallway lamp toward the rear wall and lets go.

**Context2:** Maya tilts a hanging hallway lamp toward the front door and lets go.

**Target1:** The lamp swings forward past the middle.

**Target2:** The lamp swings backward past the middle.

Review: 13w / 13w; 7w / 7w. Household baseline using 'tilts' to test opposite restoring swing direction.

### ER13d (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `brass_bell_rear_vs_front_lift` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** Eli lifts a hanging brass bell toward the rear curtain and lets go.

**Context2:** Eli lifts a hanging brass bell toward the front row and lets go.

**Target1:** The bell sweeps forward across center.

**Target2:** The bell sweeps backward across center.

Review: 13w / 13w; 6w / 6w. Stage bell baseline using 'lifts' to test restoring motion through center.

### ER13e (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `lanterns_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`outdoors_nature`)

**Context1:** Two lanterns hang on cords. Sam lifts the tan lantern rearward and the pink lantern forward before letting go.

**Context2:** Two lanterns hang on cords. Sam lifts the pink lantern rearward and the tan lantern forward before letting go.

**Target1:** The pink lantern sweeps backward through center.

**Target2:** The tan lantern sweeps backward through center.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (tan ↔ pink) querying the second-mentioned lantern's opposite sweep.

### ER13f (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `plumbs_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Two plumbs hang freely. Nora holds the dotted plumb behind center and the plain plumb ahead before releasing.

**Context2:** Two plumbs hang freely. Nora holds the plain plumb behind center and the dotted plumb ahead before releasing.

**Target1:** The dotted plumb swings forward first.

**Target2:** The plain plumb swings forward first.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (dotted ↔ plain) testing behind/ahead release to forward initial swing.

### ER13g (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `lanterns_direction_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`primary_first` | setting=`outdoors_nature` | matched=`ER13e` | parent=`ER13e`)

**Context1:** Two lanterns hang on cords. Sam lifts the pink lantern forward and the tan lantern rearward before letting go.

**Context2:** Two lanterns hang on cords. Sam lifts the tan lantern forward and the pink lantern rearward before letting go.

**Target1:** The pink lantern sweeps backward through center.

**Target2:** The tan lantern sweeps backward through center.

Review: 19w / 19w; 7w / 7w. Strict mention-order twin of `ER13e`, preserving every word while naming the backward-sweeping lantern first.

### ER13h (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `hallway_lamp_rear_vs_front_tilt` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/14, T:7/7 | control=`context_voice` | context_voice=`passive` | setting=`household_everyday` | matched=`ER13c` | parent=`ER13c`)

**Context1:** A hanging hallway lamp is tilted toward the rear wall and released by Maya.

**Context2:** A hanging hallway lamp is tilted toward the front door and released by Maya.

**Target1:** The lamp swings forward past the middle.

**Target2:** The lamp swings backward past the middle.

Review: 14w / 14w; 7w / 7w. Matched passive-voice twin of `ER13c`, holding targets fixed.

### ER13i (skill=`pendulum_and_oscillating_motion` | sub=`restoring_swing_direction_and_arc` | `brass_bell_rear_vs_front_lift` | design=`direction_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`music_recreation` | matched=`ER13d` | parent=`ER13d`)

**Context1:** Eli raises a dangling brass bell toward the rear drape and releases it.

**Context2:** Eli raises a dangling brass bell toward the front seats and releases it.

**Target1:** The bell sweeps forward across center.

**Target2:** The bell sweeps backward across center.

Review: 13w / 13w; 6w / 6w. Matched synonym-predicate twin of `ER13d`, holding targets fixed.

### ER14a (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `kitchen_lamp_far_vs_barely_lift` | design=`extent_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:8/8 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Ana lifts a hanging kitchen lamp far off to one side and releases it.

**Context2:** Ana lifts a hanging kitchen lamp barely off to one side and releases it.

**Target1:** The lamp sweeps across in a wide arc.

**Target2:** The lamp sways gently in a narrow path.

Review: 14w / 14w; 8w / 8w. Household baseline contrasting wide vs. minimal initial displacement amplitude.

### ER14b (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `tire_swing_high_vs_slightly_tilt` | design=`extent_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** Leo tilts a hanging tire swing high off to one side and lets go.

**Context2:** Leo tilts a hanging tire swing slightly off to one side and lets go.

**Target1:** The tire sweeps in a huge arc.

**Target2:** The tire rocks in a tiny path.

Review: 14w / 14w; 7w / 7w. Playground baseline contrasting high vs. slight initial tilt amplitude.

### ER14c (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `porch_lantern_early_vs_late_damping` | design=`stage_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/16, T:7/6 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** A hanging porch lantern swings free after a wide push. It is on its very first pass.

**Context2:** A hanging porch lantern swings free after a wide push. Many calm minutes have passed since.

**Target1:** The lantern sweeps broadly side to side.

**Target2:** The lantern hangs still straight down.

Review: 17w / 16w; 7w / 6w. Sequential outdoor baseline testing natural swing damping over time.

### ER14d (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `wind_chime_early_vs_late_passive` | design=`stage_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/16, T:7/6 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** A wind chime is lifted wide aside and let go. It begins its initial sweep.

**Context2:** A wind chime is lifted wide aside and let go. A quiet quarter hour goes by.

**Target1:** The chime swings far back and forth.

**Target2:** The chime rests motionless at center.

Review: 15w / 16w; 7w / 6w. Passive music baseline contrasting initial wide sweep vs. settled stillness at center.

### ER14e (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `plumb_weights_amplitude_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Sam releases two hanging plumb weights. He lifted the red weight high aside and the blue weight barely aside.

**Context2:** Sam releases two hanging plumb weights. He lifted the blue weight high aside and the red weight barely aside.

**Target1:** The red weight sweeps across a wider arc.

**Target2:** The blue weight sweeps across a wider arc.

Review: 19w / 19w; 8w / 8w. Exact word-bag swap (red ↔ blue) contrasting high vs. minimal side lift.

### ER14f (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `park_swings_damping_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Two park swings sway alone without pushes. The green swing started moments ago while the yellow swing started minutes ago.

**Context2:** Two park swings sway alone without pushes. The yellow swing started moments ago while the green swing started minutes ago.

**Target1:** The yellow swing moves in a smaller arc.

**Target2:** The green swing moves in a smaller arc.

Review: 20w / 20w; 8w / 8w. Object-first exact word-bag swap (green ↔ yellow) querying the more-damped earlier-started swing.

### ER14g (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `kitchen_lamp_far_vs_barely_lift` | design=`extent_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | matched=`ER14a` | parent=`ER14a`)

**Context1:** Ana lifts a hanging kitchen lamp far off to one side and releases it.

**Context2:** Ana lifts a hanging kitchen lamp barely off to one side and releases it.

**Target1:** The lamp swings across in broad strokes.

**Target2:** The lamp rocks softly in tiny steps.

Review: 14w / 14w; 7w / 7w. Matched target-synonym twin of `ER14a`, holding contexts fixed.

### ER14h (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `tire_swing_high_vs_slightly_tilt` | design=`extent_swap__concept_swap` | dir=`forward` | review=`A` | words=C:14/14, T:9/9 | control=`target_form` | target_form=`negated` | setting=`sports_playground` | matched=`ER14b` | parent=`ER14b`)

**Context1:** Leo tilts a hanging tire swing high off to one side and lets go.

**Context2:** Leo tilts a hanging tire swing slightly off to one side and lets go.

**Target1:** The tire does not rock in a tiny path.

**Target2:** The tire does not sweep in a wide arc.

Review: 14w / 14w; 9w / 9w. Matched negated-target twin of `ER14b` on negation-free contexts.

### ER14i (skill=`pendulum_and_oscillating_motion` | sub=`pullback_amplitude_and_damping` | `porch_lantern_early_vs_late_damping` | design=`stage_swap__concept_swap` | dir=`forward` | review=`B` | words=C:17/16, T:7/6 | control=`tense` | tense=`past` | setting=`outdoors_nature` | matched=`ER14c` | parent=`ER14c`)

**Context1:** A hanging porch lantern swung free after a wide push. It was on its very first pass.

**Context2:** A hanging porch lantern swung free after a wide push. Many calm minutes had passed since.

**Target1:** The lantern swept broadly side to side.

**Target2:** The lantern hung still straight down.

Review: 17w / 16w; 7w / 6w. Matched past-tense twin of `ER14c`.

### ER15a (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `plumb_weight_stubby_vs_trailing_string` | design=`length_swap__concept_swap` | dir=`forward` | review=`A` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** A brass plumb weight hangs on a stubby string and swings freely from a hook.

**Context2:** A brass plumb weight hangs on a lengthy string and swings freely from a hook.

**Target1:** The weight ticks back and forth quickly.

**Target2:** The weight sways back and forth slowly.

Review: 15w / 15w; 7w / 7w. Object-first workshop baseline using 'stubby'/'trailing' length synonyms.

### ER15b (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `clamped_ruler_overhang_tempo` | design=`length_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Nora flicks a clamped plastic ruler jutting barely past the desk edge.

**Context2:** Nora flicks a clamped plastic ruler jutting far past the desk edge.

**Target1:** The ruler buzzes rapidly up and down.

**Target2:** The ruler wobbles slowly up and down.

Review: 12w / 12w; 7w / 7w. Household baseline testing clamped flexible overhang length vs. vibration speed.

### ER15c (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `clock_pendulum_close_vs_way_down` | design=`length_swap__concept_swap` | dir=`forward` | review=`A` | words=C:12/13, T:7/7 | tier=`simple_baseline` | setting=`music_recreation`)

**Context1:** A clock pendulum hangs close beneath its top pin and swings freely.

**Context2:** A clock pendulum hangs way down beneath its top pin and swings freely.

**Target1:** It beats in a brisk rapid rhythm.

**Target2:** It sweeps in a slow lazy rhythm.

Review: 12w / 13w; 7w / 7w. Object-first music/clock baseline (1/2 pendulum cap) using 'close'/'way down' length wording.

### ER15d (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `keys_compact_vs_extended_lanyard` | design=`length_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:7/7 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Eli swings his keys on a compact lanyard beside a trail sign.

**Context2:** Eli swings his keys on an extended lanyard beside a trail sign.

**Target1:** The keys zip side to side swiftly.

**Target2:** The keys drift side to side slowly.

Review: 12w / 12w; 7w / 7w. Outdoor baseline using 'compact'/'extended' length wording.

### ER15e (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `swings_chain_length_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | setting=`sports_playground`)

**Context1:** Two swings move freely. The maroon swing hangs from short chains while the navy swing hangs from long chains.

**Context2:** Two swings move freely. The navy swing hangs from short chains while the maroon swing hangs from long chains.

**Target1:** The navy swing completes each sweep more slowly.

**Target2:** The maroon swing completes each sweep more slowly.

Review: 19w / 19w; 8w / 8w. Object-first exact word-bag swap (maroon ↔ navy) querying the second-mentioned slower swing.

### ER15f (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `steel_strips_overhang_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:5/5 | tier=`binding_control` | setting=`workshop_craft`)

**Context1:** Two clamped steel strips twang freely. The white strip juts barely past the vice while the black strip juts far.

**Context2:** Two clamped steel strips twang freely. The black strip juts barely past the vice while the white strip juts far.

**Target1:** The white strip vibrates faster.

**Target2:** The black strip vibrates faster.

Review: 20w / 20w; 5w / 5w. Object-first exact word-bag swap (white ↔ black) contrasting short vs. far clamped overhang.

### ER15g (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `swings_chain_length_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`sports_playground` | matched=`ER15e` | parent=`ER15e`)

**Context1:** Two swings move freely. The maroon swing hangs from short chains while the navy swing hangs from long chains.

**Context2:** Two swings move freely. The navy swing hangs from short chains while the maroon swing hangs from long chains.

**Target1:** The maroon swing finishes each sweep sooner.

**Target2:** The navy swing finishes each sweep sooner.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `ER15e`, querying the faster short-chain swing instead.

### ER15h (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `plumb_weight_stubby_vs_trailing_string` | design=`length_swap__concept_swap` | dir=`forward` | review=`B` | words=C:15/15, T:7/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_craft` | matched=`ER15a` | parent=`ER15a`)

**Context1:** A brass plumb weight dangles on a brief cord and rocks freely from a peg.

**Context2:** A brass plumb weight dangles on a tall cord and rocks freely from a peg.

**Target1:** The weight ticks back and forth quickly.

**Target2:** The weight sways back and forth slowly.

Review: 15w / 15w; 7w / 7w. Matched synonym-predicate twin of `ER15a`, holding targets fixed.

### ER15i (skill=`pendulum_and_oscillating_motion` | sub=`length_and_oscillation_tempo` | `keys_compact_vs_extended_lanyard` | design=`length_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/12, T:9/9 | control=`target_form` | target_form=`negated` | setting=`outdoors_nature` | matched=`ER15d` | parent=`ER15d`)

**Context1:** Eli swings his keys on a compact lanyard beside a trail sign.

**Context2:** Eli swings his keys on an extended lanyard beside a trail sign.

**Target1:** The keys do not drift back and forth slowly.

**Target2:** The keys do not zip back and forth quickly.

Review: 12w / 12w; 9w / 9w. Matched negated-target twin of `ER15d` on negation-free contexts.

### ER16a (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `plastic_strip_vibration_reverse` | design=`outcome_swap__length_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:7/6 | tier=`simple_baseline` | setting=`household_everyday`)

**Context1:** Flicked downward at the desk edge, a clamped plastic strip buzzes rapidly up and down.

**Context2:** Flicked downward at the desk edge, a clamped plastic strip wobbles slowly up and down.

**Target1:** Only a stubby tip overhangs the edge.

**Target2:** An extended section overhangs the edge.

Review: 15w / 15w; 7w / 6w. Reverse diagnostic inferring stubby vs. extended clamped overhang from vibration tempo.

### ER16b (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `park_swing_tempo_reverse` | design=`outcome_swap__length_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`sports_playground`)

**Context1:** An empty swing rocks back and forth in quick rapid beats.

**Context2:** An empty swing rocks back and forth in slow lazy sweeps.

**Target1:** Its chains are quite brief.

**Target2:** Its chains are very lengthy.

Review: 11w / 11w; 5w / 5w. Object-first reverse diagnostic inferring brief vs. lengthy swing chains from tempo.

### ER16c (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `camp_lantern_direction_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:8/8 | tier=`simple_baseline` | setting=`outdoors_nature`)

**Context1:** Maya lets go of a hanging camp lantern. Right away it sweeps swiftly forward through center.

**Context2:** Maya lets go of a hanging camp lantern. Right away it sweeps swiftly backward through center.

**Target1:** Maya held the lantern toward the rear first.

**Target2:** Maya held the lantern toward the front first.

Review: 16w / 16w; 8w / 8w. Reverse diagnostic inferring starting side (rear/front) from opposite initial sweep (forward/backward).

### ER16d (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `brass_plumb_amplitude_reverse` | design=`outcome_swap__extent_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_craft`)

**Context1:** Sam frees a hanging brass plumb from his hand. It sweeps wide across the whole bench.

**Context2:** Sam frees a hanging brass plumb from his hand. It trembles barely past the middle.

**Target1:** Sam raised the plumb far aside first.

**Target2:** Sam raised the plumb slightly aside first.

Review: 16w / 15w; 7w / 7w. Reverse diagnostic inferring wide vs. slight initial lift from observed swing arc.

### ER16e (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `wind_chimes_amplitude_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:8/8 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Maya lets go of two wind chimes. The crimson chime sweeps wide while the violet chime barely sways.

**Context2:** Maya lets go of two wind chimes. The violet chime sweeps wide while the crimson chime barely sways.

**Target1:** Maya lifted the crimson chime farther aside first.

**Target2:** Maya lifted the violet chime farther aside first.

Review: 18w / 18w; 8w / 8w. Active exact word-bag swap (crimson ↔ violet) reverse diagnostic inferring larger lift.

### ER16f (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `kitchen_lamps_tempo_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:8/8 | tier=`binding_control` | setting=`household_everyday`)

**Context1:** Two hanging kitchen lamps sway freely. The striped lamp beats briskly while the spotted lamp drifts slowly.

**Context2:** Two hanging kitchen lamps sway freely. The spotted lamp beats briskly while the striped lamp drifts slowly.

**Target1:** The spotted lamp hangs on a lengthier cord.

**Target2:** The striped lamp hangs on a lengthier cord.

Review: 17w / 17w; 8w / 8w. Object-first exact word-bag swap (striped ↔ spotted) reverse diagnostic querying the slower longer cord.

### ER16g (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `porch_bells_direction_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`music_recreation`)

**Context1:** Two stage bells swing free. The dotted bell glides backward first while the plain bell glides forward first.

**Context2:** Two stage bells swing free. The plain bell glides backward first while the dotted bell glides forward first.

**Target1:** The dotted bell started out in front.

**Target2:** The plain bell started out in front.

Review: 18w / 18w; 7w / 7w. Object-first exact word-bag swap (dotted ↔ plain) reverse diagnostic inferring front starting side.

### ER16h (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `wind_chimes_amplitude_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:18/18, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | setting=`music_recreation` | matched=`ER16e` | parent=`ER16e`)

**Context1:** Maya lets go of two wind chimes. The violet chime barely sways while the crimson chime sweeps wide.

**Context2:** Maya lets go of two wind chimes. The crimson chime barely sways while the violet chime sweeps wide.

**Target1:** Maya lifted the crimson chime farther aside first.

**Target2:** Maya lifted the violet chime farther aside first.

Review: 18w / 18w; 8w / 8w. Strict mention-order twin of `ER16e`, preserving every word while naming the wide-sweeping chime second.

### ER16i (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `plastic_strip_vibration_reverse` | design=`outcome_swap__length_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:15/15, T:8/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household_everyday` | matched=`ER16a` | parent=`ER16a`)

**Context1:** Flicked downward at the desk edge, a clamped plastic strip buzzes rapidly up and down.

**Context2:** Flicked downward at the desk edge, a clamped plastic strip wobbles slowly up and down.

**Target1:** Only a brief piece juts past the desk.

**Target2:** A lengthy span juts past the desk.

Review: 15w / 15w; 8w / 7w. Matched target-synonym twin of `ER16a`, holding contexts fixed.

### ER16j (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `kitchen_lamps_tempo_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`B` | words=C:17/17, T:8/8 | control=`target_polarity` | target_polarity=`converse` | setting=`household_everyday` | matched=`ER16f` | parent=`ER16f`)

**Context1:** Two hanging kitchen lamps sway freely. The striped lamp beats briskly while the spotted lamp drifts slowly.

**Context2:** Two hanging kitchen lamps sway freely. The spotted lamp beats briskly while the striped lamp drifts slowly.

**Target1:** The striped lamp hangs on a briefer cord.

**Target2:** The spotted lamp hangs on a briefer cord.

Review: 17w / 17w; 8w / 8w. Matched converse-polarity twin of `ER16f`, querying the faster short-cord lamp instead.

### ER16k (skill=`pendulum_and_oscillating_motion` | sub=`reverse_oscillation_inference` | `camp_lantern_direction_reverse` | design=`outcome_swap__direction_swap` | dir=`reverse_diagnostic` | review=`A` | words=C:16/16, T:9/9 | control=`tense` | tense=`past` | setting=`outdoors_nature` | matched=`ER16c` | parent=`ER16c`)

**Context1:** Maya let go of a hanging camp lantern. Right away it swept swiftly forward through center.

**Context2:** Maya let go of a hanging camp lantern. Right away it swept swiftly backward through center.

**Target1:** Maya had held the lantern toward the rear first.

**Target2:** Maya had held the lantern toward the front first.

Review: 16w / 16w; 9w / 9w. Matched past-tense twin of `ER16c`.

### ER17a (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | cue_alignment=`aligned` | setting=`workshop_craft` | grid=`ER17` | row_factor=`aligned` | column_factor=`correct_first` | matched=`ER17b`)

**Context1:** Maya flexes two rods before releasing. The thick brown rod is elastic while the thin gray rod is wax.

**Context2:** Maya flexes two rods before releasing. The thick gray rod is elastic while the thin brown rod is wax.

**Target1:** Only the brown rod straightens out.

**Target2:** Only the gray rod straightens out.

Review: 19w / 19w; 6w / 6w. Aligned-cue baseline paired with ER17b on identical targets (thick + elastic vs. thin + wax).

### ER17b (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | cue_alignment=`conflicting` | setting=`workshop_craft` | grid=`ER17` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`ER17a`)

**Context1:** Maya flexes two rods before releasing. The thin brown rod is elastic while the thick gray rod is wax.

**Context2:** Maya flexes two rods before releasing. The thin gray rod is elastic while the thick brown rod is wax.

**Target1:** Only the brown rod straightens out.

**Target2:** Only the gray rod straightens out.

Review: 19w / 19w; 6w / 6w. Conflicting-cue twin of ER17a on identical targets; defeats a thick-recovers heuristic.

### ER17c (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `foam_cube_vs_dough_block_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:14/15, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_everyday`)

**Context1:** Eli squishes a tiny springy foam sponge in his palm and opens his hand.

**Context2:** Eli squishes a huge heavy bread dough loaf in his palm and opens his hand.

**Target1:** It puffs back to full thickness.

**Target2:** It stays dented out of shape.

Review: 14w / 15w; 6w / 6w. Single-object conflicting baseline opposing tiny springy foam against huge dough block.

### ER17d (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `seat_pad_vs_sandbag_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`sports_playground`)

**Context1:** Pressed down hard then freed, a slim elastic pad sits on a bench.

**Context2:** Pressed down hard then freed, a bulky cloth sandbag sits on a bench.

**Target1:** It swells back plump right away.

**Target2:** It stays slumped out of shape.

Review: 13w / 13w; 6w / 6w. Object-first conflicting baseline opposing slim elastic pad against bulky sandbag.

### ER17e (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `sticks_plastic_vs_wax_size_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`outdoors_nature`)

**Context1:** Bowed sideways then freed, the wide white stick is wax and the slim black stick is springy plastic.

**Context2:** Bowed sideways then freed, the wide black stick is wax and the slim white stick is springy plastic.

**Target1:** The black stick straightens with a crisp snap.

**Target2:** The white stick straightens with a crisp snap.

Review: 18w / 18w; 8w / 8w. Object-first conflicting exact word-bag swap (purple ↔ teal) querying second-mentioned slim elastic stick.

### ER17f (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `loops_rubber_vs_putty_size_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:20/20, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`music_recreation`)

**Context1:** Nora tugs two loops wide then lets go. One thin red silicone loop sits beside a thick blue putty loop.

**Context2:** Nora tugs two loops wide then lets go. One thin blue silicone loop sits beside a thick red putty loop.

**Target1:** The red loop returns to its resting size.

**Target2:** The blue loop returns to its resting size.

Review: 20w / 20w; 8w / 8w. Conflicting exact word-bag swap (red ↔ blue) opposing thin silicone loop against thick putty loop.

### ER17g (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`workshop_craft` | grid=`ER17` | row_factor=`aligned` | column_factor=`correct_second` | matched=`ER17a, ER17h` | parent=`ER17a`)

**Context1:** Maya flexes two rods before releasing. The thin gray rod is wax while the thick brown rod is elastic.

**Context2:** Maya flexes two rods before releasing. The thin brown rod is wax while the thick gray rod is elastic.

**Target1:** Only the brown rod straightens out.

**Target2:** Only the gray rod straightens out.

Review: 19w / 19w; 6w / 6w. Strict mention-order twin of `ER17a` (aligned, elastic rod second); completes 2×2 grid with `ER17a`, `ER17b`, `ER17h`.

### ER17h (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `rods_elastic_vs_wax_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_craft` | grid=`ER17` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`ER17b, ER17g` | parent=`ER17b`)

**Context1:** Maya flexes two rods before releasing. The thick gray rod is wax while the thin brown rod is elastic.

**Context2:** Maya flexes two rods before releasing. The thick brown rod is wax while the thin gray rod is elastic.

**Target1:** Only the brown rod straightens out.

**Target2:** Only the gray rod straightens out.

Review: 19w / 19w; 6w / 6w. Strict mention-order twin of `ER17b` (conflicting, elastic rod second); completes 2×2 grid with `ER17a`, `ER17b`, `ER17g`.

### ER17i (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `foam_cube_vs_dough_block_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:16/17, T:6/6 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`household_everyday` | matched=`ER17c` | parent=`ER17c`)

**Context1:** A tiny springy foam sponge is squished by Eli in his palm before he lets go.

**Context2:** A huge heavy bread dough loaf is squished by Eli in his palm before he lets go.

**Target1:** It puffs back to full thickness.

**Target2:** It stays dented out of shape.

Review: 16w / 17w; 6w / 6w. Matched passive-voice twin of `ER17c`, holding targets fixed.

### ER17j (skill=`elasticity_and_restoring_motion_dissociation` | sub=`recovery_elasticity_vs_size` | `seat_pad_vs_sandbag_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`sports_playground` | matched=`ER17d` | parent=`ER17d`)

**Context1:** Squashed down firmly then released, a thin springy cushion rests on a bench.

**Context2:** Squashed down firmly then released, a heavy linen sandbag rests on a bench.

**Target1:** It swells back plump right away.

**Target2:** It stays slumped out of shape.

Review: 13w / 13w; 6w / 6w. Matched synonym-predicate twin of `ER17d`, holding targets fixed.

### ER18a (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | cue_alignment=`aligned` | setting=`outdoors_nature` | grid=`ER18` | row_factor=`aligned` | column_factor=`correct_first` | matched=`ER18b`)

**Context1:** Sam unhooks two elastic cords. The thick purple cord is stretched taut while the thin teal cord hangs slack.

**Context2:** Sam unhooks two elastic cords. The thick teal cord is stretched taut while the thin purple cord hangs slack.

**Target1:** The purple cord recoils with a sharp snap.

**Target2:** The teal cord recoils with a sharp snap.

Review: 19w / 19w; 8w / 8w. Aligned-cue baseline paired with ER18b on identical targets (thick + taut vs. thin + slack).

### ER18b (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | cue_alignment=`conflicting` | setting=`outdoors_nature` | grid=`ER18` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`ER18a`)

**Context1:** Sam unhooks two elastic cords. The thin purple cord is stretched taut while the thick teal cord hangs slack.

**Context2:** Sam unhooks two elastic cords. The thin teal cord is stretched taut while the thick purple cord hangs slack.

**Target1:** The purple cord recoils with a sharp snap.

**Target2:** The teal cord recoils with a sharp snap.

Review: 19w / 19w; 8w / 8w. Conflicting-cue twin of ER18a on identical targets; defeats a thick-cord-snaps heuristic.

### ER18c (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `guitar_string_thin_taut_vs_thick_loose` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:5/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`music_recreation`)

**Context1:** Ana unhooks a thin taut guitar string from its peg.

**Context2:** Ana unhooks a thick loose guitar string from its peg.

**Target1:** The string snaps back crisply.

**Target2:** The string drops limp right down.

Review: 10w / 10w; 5w / 6w. Single-object conflicting music baseline opposing thin taut string against thick loose string.

### ER18d (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `bench_strap_slim_taut_vs_heavy_slack` | design=`state_swap__concept_swap` | dir=`forward` | review=`A` | words=C:11/12, T:6/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`workshop_craft`)

**Context1:** A slim elastic strap pulled taut slips off a workbench clamp.

**Context2:** A heavy thick tow strap left slack slips off a workbench clamp.

**Target1:** It recoils back in a flash.

**Target2:** It settles gently onto the floor.

Review: 11w / 12w; 6w / 6w. Object-first conflicting craft baseline opposing slim taut strap against thick slack strap.

### ER18e (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `gym_straps_tension_thickness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_playground`)

**Context1:** Leo frees two gym straps at once. One bulky maroon strap hangs slack beside a slim taut navy strap.

**Context2:** Leo frees two gym straps at once. One bulky navy strap hangs slack beside a slim taut maroon strap.

**Target1:** The navy strap darts back immediately.

**Target2:** The maroon strap darts back immediately.

Review: 19w / 19w; 6w / 6w. Conflicting exact word-bag swap (maroon ↔ navy) querying the second-mentioned slim taut strap.

### ER18f (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `luggage_bands_tension_thickness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`household_everyday`)

**Context1:** Maya releases two luggage bands. A slim dotted band starts stretched tight and a thick plain band stays loose.

**Context2:** Maya releases two luggage bands. A slim plain band starts stretched tight and a thick dotted band stays loose.

**Target1:** The dotted band whips back in a flash.

**Target2:** The plain band whips back in a flash.

Review: 19w / 19w; 8w / 8w. Conflicting exact word-bag swap (dotted ↔ plain) opposing slim tight band against thick loose band.

### ER18g (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `guitar_string_thin_taut_vs_thick_loose` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:10/10, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`music_recreation` | matched=`ER18c` | parent=`ER18c`)

**Context1:** Ana unhooks a thin taut guitar string from its peg.

**Context2:** Ana unhooks a thick loose guitar string from its peg.

**Target1:** The string zips back swiftly.

**Target2:** The string falls slack without recoil.

Review: 10w / 10w; 5w / 6w. Matched target-synonym twin of `ER18c`, holding contexts fixed.

### ER18h (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `bench_strap_slim_taut_vs_heavy_slack` | design=`state_swap__concept_swap` | dir=`forward` | review=`B` | words=C:11/12, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`workshop_craft` | matched=`ER18d` | parent=`ER18d`)

**Context1:** A slim elastic strap pulled taut slips off a workbench clamp.

**Context2:** A heavy thick tow strap left slack slips off a workbench clamp.

**Target1:** It does not settle gently down.

**Target2:** It does not recoil back swiftly.

Review: 11w / 12w; 6w / 6w. Matched negated-target twin of `ER18d` on negation-free contexts.

### ER18i (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `gym_straps_tension_thickness_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`sports_playground` | matched=`ER18e` | parent=`ER18e`)

**Context1:** Leo frees two gym straps at once. One bulky maroon strap hangs slack beside a slim taut navy strap.

**Context2:** Leo frees two gym straps at once. One bulky navy strap hangs slack beside a slim taut maroon strap.

**Target1:** The maroon strap stays limp and still.

**Target2:** The navy strap stays limp and still.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `ER18e`, querying the bulky slack strap instead.

### ER18j (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`outdoors_nature` | supplement=`dissociation` | grid=`ER18` | row_factor=`aligned` | column_factor=`correct_second` | matched=`ER18a` | parent=`ER18a`)

**Context1:** Sam unhooks two elastic cords. The thin teal cord hangs slack while the thick purple cord is stretched taut.

**Context2:** Sam unhooks two elastic cords. The thin purple cord hangs slack while the thick teal cord is stretched taut.

**Target1:** The purple cord recoils with a sharp snap.

**Target2:** The teal cord recoils with a sharp snap.

Review: 19w / 19w; 8w / 8w. Matched to `ER18a`. Reverse the order of the two objects.

### ER18k (skill=`elasticity_and_restoring_motion_dissociation` | sub=`active_stretch_vs_cord_thickness` | `camp_cords_tension_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:8/8 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`outdoors_nature` | supplement=`dissociation` | grid=`ER18` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`ER18b` | parent=`ER18b`)

**Context1:** Sam unhooks two elastic cords. The thick teal cord hangs slack while the thin purple cord is stretched taut.

**Context2:** Sam unhooks two elastic cords. The thick purple cord hangs slack while the thin teal cord is stretched taut.

**Target1:** The purple cord recoils with a sharp snap.

**Target2:** The teal cord recoils with a sharp snap.

Review: 19w / 19w; 8w / 8w. Matched to `ER18b`. Reverse the order of the two objects.

### ER19a (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `rubber_bead_vs_clay_lump_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`household_everyday`)

**Context1:** Nora drops a tiny bouncy rubber pellet onto stone tile from waist height.

**Context2:** Nora drops a huge heavy clay chunk onto stone tile from waist height.

**Target1:** It springs far off the floor.

**Target2:** It lands flat with a dull thud.

Review: 13w / 13w; 6w / 7w. Single-object conflicting baseline opposing tiny bouncy rubber bead against huge heavy clay lump.

### ER19b (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `glass_marble_vs_sandbag_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:4/4 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`sports_playground`)

**Context1:** Falling onto gym hardwood, a small light glass marble strikes the floor.

**Context2:** Falling onto gym hardwood, a large heavy sandbag strikes the floor.

**Target1:** It leaps briskly upward.

**Target2:** It stays settled flat.

Review: 12w / 11w; 4w / 4w. Object-first conflicting gym baseline opposing small glass marble against large heavy sandbag.

### ER19c (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | cue_alignment=`aligned` | setting=`outdoors_nature` | grid=`ER19` | row_factor=`aligned` | column_factor=`correct_first` | matched=`ER19d`)

**Context1:** Dropped onto granite, the large crimson puck is firm rubber while the small violet puck is soft dough.

**Context2:** Dropped onto granite, the large violet puck is firm rubber while the small crimson puck is soft dough.

**Target1:** The crimson puck hops much higher.

**Target2:** The violet puck hops much higher.

Review: 18w / 18w; 6w / 6w. Aligned-cue baseline paired with ER19d on identical targets (large + rubber vs. small + dough).

### ER19d (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | cue_alignment=`conflicting` | setting=`outdoors_nature` | grid=`ER19` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`ER19c`)

**Context1:** Dropped onto granite, the small crimson puck is firm rubber while the large violet puck is soft dough.

**Context2:** Dropped onto granite, the small violet puck is firm rubber while the large crimson puck is soft dough.

**Target1:** The crimson puck hops much higher.

**Target2:** The violet puck hops much higher.

Review: 18w / 18w; 6w / 6w. Conflicting-cue twin of ER19c on identical targets; defeats a larger-bounces-higher heuristic.

### ER19e (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_clay_vs_rubber_size_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_playground`)

**Context1:** Two pucks hit concrete together. One large tan clay puck drops beside a small bouncy pink acrylic puck.

**Context2:** Two pucks hit concrete together. One large pink clay puck drops beside a small bouncy tan acrylic puck.

**Target1:** The pink puck pops up cleanly from concrete.

**Target2:** The tan puck pops up cleanly from concrete.

Review: 18w / 18w; 8w / 8w. Object-first conflicting exact word-bag swap (tan ↔ pink) querying the second-mentioned small rubber puck.

### ER19f (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `rings_nylon_vs_putty_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:19/19, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`workshop_craft`)

**Context1:** Eli drops two rings onto steel. A light white nylon ring falls next to a heavy black putty ring.

**Context2:** Eli drops two rings onto steel. A light black nylon ring falls next to a heavy white putty ring.

**Target1:** The white ring kicks high off steel.

**Target2:** The black ring kicks high off steel.

Review: 19w / 19w; 7w / 7w. Conflicting exact word-bag swap (white ↔ black) opposing light nylon ring against heavy putty ring.

### ER19g (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `rubber_bead_vs_clay_lump_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/7 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household_everyday` | matched=`ER19a` | parent=`ER19a`)

**Context1:** Nora releases a small elastic rubber pellet over stone tile from waist height.

**Context2:** Nora releases a large massive clay hunk over stone tile from waist height.

**Target1:** It springs far off the floor.

**Target2:** It lands flat with a dull thud.

Review: 13w / 13w; 6w / 7w. Matched synonym-predicate twin of `ER19a`, holding targets fixed.

### ER19h (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `glass_marble_vs_sandbag_size_conflict` | design=`property_size_swap__concept_swap` | dir=`forward` | review=`B` | words=C:12/11, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`sports_playground` | matched=`ER19b` | parent=`ER19b`)

**Context1:** Falling onto gym hardwood, a small light glass marble strikes the floor.

**Context2:** Falling onto gym hardwood, a large heavy sandbag strikes the floor.

**Target1:** It does not stay settled flat.

**Target2:** It does not leap back upward.

Review: 12w / 11w; 6w / 6w. Matched negated-target twin of `ER19b` on negation-free contexts.

### ER19i (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_clay_vs_rubber_size_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:18/18, T:8/8 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`sports_playground` | matched=`ER19e` | parent=`ER19e`)

**Context1:** Two pucks hit concrete together. One large tan clay puck dropped beside a small bouncy pink acrylic puck.

**Context2:** Two pucks hit concrete together. One large pink clay puck dropped beside a small bouncy tan acrylic puck.

**Target1:** The pink puck popped up cleanly from concrete.

**Target2:** The tan puck popped up cleanly from concrete.

Review: 18w / 18w; 8w / 8w. Matched past-tense twin of `ER19e`.

### ER19j (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`outdoors_nature` | supplement=`dissociation` | grid=`ER19` | row_factor=`aligned` | column_factor=`correct_second` | matched=`ER19c` | parent=`ER19c`)

**Context1:** Dropped onto granite, the small violet puck is soft dough while the large crimson puck is firm rubber.

**Context2:** Dropped onto granite, the small crimson puck is soft dough while the large violet puck is firm rubber.

**Target1:** The crimson puck hops much higher.

**Target2:** The violet puck hops much higher.

Review: 18w / 18w; 6w / 6w. Matched to `ER19c`. Reverse the order of the two objects.

### ER19k (skill=`elasticity_and_restoring_motion_dissociation` | sub=`rebound_elasticity_vs_size_or_weight` | `pucks_rubber_vs_dough_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`outdoors_nature` | supplement=`dissociation` | grid=`ER19` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`ER19d` | parent=`ER19d`)

**Context1:** Dropped onto granite, the large violet puck is soft dough while the small crimson puck is firm rubber.

**Context2:** Dropped onto granite, the large crimson puck is soft dough while the small violet puck is firm rubber.

**Target1:** The crimson puck hops much higher.

**Target2:** The violet puck hops much higher.

Review: 18w / 18w; 6w / 6w. Matched to `ER19d`. Reverse the order of the two objects.

### ER20a (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `stones_length_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | cue_alignment=`aligned` | setting=`workshop_craft` | grid=`ER20` | row_factor=`aligned` | column_factor=`correct_first` | matched=`ER20b`)

**Context1:** Swinging freely, the light green stone has a short string while the heavy yellow stone has a long string.

**Context2:** Swinging freely, the light yellow stone has a short string while the heavy green stone has a long string.

**Target1:** The green stone completes each swing sooner.

**Target2:** The yellow stone completes each swing sooner.

Review: 19w / 19w; 7w / 7w. Compare swing periods while varying weight and string length.

### ER20b (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `stones_length_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | cue_alignment=`conflicting` | setting=`workshop_craft` | grid=`ER20` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`ER20a`)

**Context1:** Swinging freely, the heavy green stone has a short string while the light yellow stone has a long string.

**Context2:** Swinging freely, the heavy yellow stone has a short string while the light green stone has a long string.

**Target1:** The green stone completes each swing sooner.

**Target2:** The yellow stone completes each swing sooner.

Review: 19w / 19w; 7w / 7w. Compare swing periods while varying weight and string length.

### ER20c (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `lantern_heavy_stubby_vs_light_trailing` | design=`length_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:6/7 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`outdoors_nature`)

**Context1:** A heavy iron lantern swings on a stubby cord beneath a porch beam.

**Context2:** A light tin lantern swings on a lengthy cord beneath a porch beam.

**Target1:** Each full swing takes little time.

**Target2:** Each full swing takes a long time.

Review: 13w / 13w; 6w / 7w. Single-object conflicting outdoor baseline using 'stubby'/'trailing' cord lengths.

### ER20d (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `chime_heavy_close_vs_light_way_down` | design=`length_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/14, T:5/6 | tier=`simple_baseline` | cue_alignment=`conflicting` | setting=`music_recreation`)

**Context1:** A heavy brass wind chime hangs close under its hook and swings freely.

**Context2:** A light wood wind chime hangs way down under its hook and swings freely.

**Target1:** Each swing takes little time.

**Target2:** Each swing takes a long time.

Review: 13w / 14w; 5w / 6w. Single-object conflicting music baseline contrasting heavy close chime vs. light low-hung chime.

### ER20e (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `keys_length_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`B` | words=C:18/18, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`household_everyday`)

**Context1:** Two keys sway freely. One light striped key hangs way down beside a heavy spotted key close up.

**Context2:** Two keys sway freely. One light spotted key hangs way down beside a heavy striped key close up.

**Target1:** The spotted key completes each swing sooner.

**Target2:** The striped key completes each swing sooner.

Review: 18w / 18w; 7w / 7w. Object-first conflicting exact word-bag swap (striped ↔ spotted) querying the second-mentioned heavy close key.

### ER20f (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `gym_rings_length_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`sports_playground`)

**Context1:** Two gym rings sway freely. The heavy red ring has short ropes while the light blue ring has lengthy ropes.

**Context2:** Two gym rings sway freely. The heavy blue ring has short ropes while the light red ring has lengthy ropes.

**Target1:** The red ring completes each swing sooner.

**Target2:** The blue ring completes each swing sooner.

Review: 20w / 20w; 7w / 7w. Compare swing periods for short and long ropes.

### ER20g (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `lantern_heavy_stubby_vs_light_trailing` | design=`length_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/13, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`outdoors_nature` | matched=`ER20c` | parent=`ER20c`)

**Context1:** A heavy iron lantern swings on a stubby cord beneath a porch beam.

**Context2:** A light tin lantern swings on a lengthy cord beneath a porch beam.

**Target1:** It makes many swings in a minute.

**Target2:** It makes few swings in a minute.

Review: 13w / 13w; 7w / 7w. Matched target-synonym twin of `ER20c`, holding contexts fixed.

### ER20h (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `gym_rings_length_weight_conflict_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:20/20, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`sports_playground` | matched=`ER20f` | parent=`ER20f`)

**Context1:** Two gym rings sway freely. The heavy red ring has short ropes while the light blue ring has lengthy ropes.

**Context2:** Two gym rings sway freely. The heavy blue ring has short ropes while the light red ring has lengthy ropes.

**Target1:** The blue ring takes longer per swing.

**Target2:** The red ring takes longer per swing.

Review: 20w / 20w; 7w / 7w. Compare swing periods for short and long ropes.

### ER20i (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `chime_heavy_close_vs_light_way_down` | design=`length_weight_swap__concept_swap` | dir=`forward` | review=`B` | words=C:13/14, T:5/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`music_recreation` | matched=`ER20d` | parent=`ER20d`)

**Context1:** A heavy brass wind chime hung close under its hook and swung freely.

**Context2:** A light wood wind chime hung way down under its hook and swung freely.

**Target1:** Each swing took little time.

**Target2:** Each swing took a long time.

Review: 13w / 14w; 5w / 6w. Matched past-tense twin of `ER20d`.

### ER20j (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `stones_length_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`workshop_craft` | supplement=`dissociation` | grid=`ER20` | row_factor=`aligned` | column_factor=`correct_second` | matched=`ER20a` | parent=`ER20a`)

**Context1:** Swinging freely, the heavy yellow stone has a long string while the light green stone has a short string.

**Context2:** Swinging freely, the heavy green stone has a long string while the light yellow stone has a short string.

**Target1:** The green stone completes each swing sooner.

**Target2:** The yellow stone completes each swing sooner.

Review: 19w / 19w; 7w / 7w. Matched to `ER20a`. Reverse the order of the two objects.

### ER20k (skill=`elasticity_and_restoring_motion_dissociation` | sub=`pendulum_length_vs_weight` | `stones_length_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`A` | words=C:19/19, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_craft` | supplement=`dissociation` | grid=`ER20` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`ER20b` | parent=`ER20b`)

**Context1:** Swinging freely, the light yellow stone has a long string while the heavy green stone has a short string.

**Context2:** Swinging freely, the light green stone has a long string while the heavy yellow stone has a short string.

**Target1:** The green stone completes each swing sooner.

**Target2:** The yellow stone completes each swing sooner.

Review: 19w / 19w; 7w / 7w. Matched to `ER20b`. Reverse the order of the two objects.
