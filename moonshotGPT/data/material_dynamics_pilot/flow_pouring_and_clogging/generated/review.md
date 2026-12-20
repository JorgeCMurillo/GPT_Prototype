# Material dynamics: flow_pouring_and_clogging

Compiled release `material_dynamics_v0_1` containing **158 pairs** across **1 family**, **4 skills**, **16 sub-scenarios**, and **104 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `flow_pouring_and_clogging` | `liquid_viscosity_and_flow_rate` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `flow_pouring_and_clogging` | `temperature_thinning_and_clinging_flow` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `flow_pouring_and_clogging` | `granular_pouring_clumping_and_jamming` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `flow_pouring_and_clogging` | `flow_and_clogging_dissociation` | 4 | 32 | 47 (32 + 15) | 25.00% |

## Family: `flow_pouring_and_clogging` (104 scenes, 158 pairs)

### FP01a (skill=`liquid_viscosity_and_flow_rate` | sub=`pouring_from_tilted_vessels` | `pitcher_vinegar_vs_molasses` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:7/7, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Maya tips a pitcher of vinegar sideways.

**Context2:** Maya tips a pitcher of molasses sideways.

**Target1:** The stream gushes out briskly.

**Target2:** The stream creeps out slowly.

Review: 7w / 7w; 5w / 5w. Household pitcher pour contrasting vinegar vs molasses; parent for passive `FP01h`.

### FP01b (skill=`liquid_viscosity_and_flow_rate` | sub=`pouring_from_tilted_vessels` | `can_alcohol_vs_motor_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A mechanic tilts a can of rubbing alcohol downward.

**Context2:** A mechanic tilts a can of motor oil downward.

**Target1:** The liquid rushes past the lip.

**Target2:** The liquid drags past the lip.

Review: 9w / 9w; 6w / 6w. Workshop pour contrasting rubbing alcohol vs motor oil; parent for `FP01i`.

### FP01c (skill=`liquid_viscosity_and_flow_rate` | sub=`pouring_from_tilted_vessels` | `mug_apple_juice_vs_honey` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At camp, Sam leans a mug of apple juice over.

**Context2:** At camp, Sam leans a mug of honey over.

**Target1:** The pour surges out fast.

**Target2:** The pour oozes out slowly.

Review: 10w / 9w; 5w / 5w. Camp mug pour contrasting apple juice vs honey.

### FP01d (skill=`liquid_viscosity_and_flow_rate` | sub=`pouring_from_tilted_vessels` | `tin_water_vs_wet_paint` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Near a curb, a painter upends a tin of water.

**Context2:** Near a curb, a painter upends a tin of wet paint.

**Target1:** The contents splash out rapidly.

**Target2:** The contents slump out sluggishly.

Review: 10w / 11w; 5w / 5w. Curbside paint-tin contrast between water vs wet paint.

### FP01e (skill=`liquid_viscosity_and_flow_rate` | sub=`pouring_from_tilted_vessels` | `jug_iced_tea_vs_corn_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Beside the bleachers, Nora angles a jug of iced tea.

**Context2:** Beside the bleachers, Nora angles a jug of corn syrup.

**Target1:** The mouth clears right away.

**Target2:** The mouth trickles for minutes.

Review: 10w / 10w; 5w / 5w. Bleacher jug contrast between iced tea vs corn syrup.

### FP01f (skill=`liquid_viscosity_and_flow_rate` | sub=`pouring_from_tilted_vessels` | `jars_milk_vs_maple_syrup_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Tipped sideways, the left jar pours milk and the right jar pours maple syrup.

**Context2:** Tipped sideways, the right jar pours milk and the left jar pours maple syrup.

**Target1:** The left jar empties first.

**Target2:** The right jar empties first.

Review: 14w / 14w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting milk vs maple syrup; parent for `FP01g`.

### FP01g (skill=`liquid_viscosity_and_flow_rate` | sub=`pouring_from_tilted_vessels` | `jars_milk_vs_maple_syrup_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP01f` | parent=`FP01f`)

**Context1:** Tipped sideways, the right jar pours maple syrup and the left jar pours milk.

**Context2:** Tipped sideways, the left jar pours maple syrup and the right jar pours milk.

**Target1:** The left jar empties first.

**Target2:** The right jar empties first.

Review: 14w / 14w; 5w / 5w. Strict mention-order twin of `FP01f`, preserving every word while naming maple syrup first.

### FP01h (skill=`liquid_viscosity_and_flow_rate` | sub=`pouring_from_tilted_vessels` | `pitcher_vinegar_vs_molasses` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP01a` | parent=`FP01a`)

**Context1:** A pitcher of vinegar is tipped sideways by Maya.

**Context2:** A pitcher of molasses is tipped sideways by Maya.

**Target1:** The stream gushes out briskly.

**Target2:** The stream creeps out slowly.

Review: 9w / 9w; 5w / 5w. Matched passive-voice twin of `FP01a` holding targets fixed.

### FP01i (skill=`liquid_viscosity_and_flow_rate` | sub=`pouring_from_tilted_vessels` | `can_alcohol_vs_motor_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP01b` | parent=`FP01b`)

**Context1:** A mechanic tilts a can of rubbing alcohol downward.

**Context2:** A mechanic tilts a can of motor oil downward.

**Target1:** The liquid shoots past the lip.

**Target2:** The liquid crawls past the lip.

Review: 9w / 9w; 6w / 6w. Matched target-synonym twin of `FP01b` holding contexts fixed.

### FP02a (skill=`liquid_viscosity_and_flow_rate` | sub=`dripping_and_draining_through_openings` | `funnel_broth_vs_honey` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/8, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Owen pours clear broth into a narrow kitchen funnel.

**Context2:** Owen pours honey into a narrow kitchen funnel.

**Target1:** The funnel drains rapidly.

**Target2:** The funnel backs up.

Review: 9w / 8w; 4w / 4w. Kitchen funnel draining contrast between clear broth vs honey; parent for `FP02g`.

### FP02b (skill=`liquid_viscosity_and_flow_rate` | sub=`dripping_and_draining_through_openings` | `dipstick_water_vs_motor_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/9, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A worker lifts a dipstick out of water.

**Context2:** A worker lifts a dipstick out of motor oil.

**Target1:** The dipstick sheds drops rapidly.

**Target2:** The dipstick holds clinging beads.

Review: 8w / 9w; 5w / 5w. Workshop dipstick dripping contrast between water vs motor oil; zero context negation, parent for `FP02h`.

### FP02c (skill=`liquid_viscosity_and_flow_rate` | sub=`dripping_and_draining_through_openings` | `spout_cranberry_vs_maple_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** On a trail, Eli opens a spout holding cranberry juice.

**Context2:** On a trail, Eli opens a spout holding maple syrup.

**Target1:** The spout shoots a lively jet.

**Target2:** The spout trails a heavy ribbon.

Review: 10w / 10w; 6w / 6w. Trail canteen spout contrast between cranberry juice vs maple syrup.

### FP02d (skill=`liquid_viscosity_and_flow_rate` | sub=`dripping_and_draining_through_openings` | `tap_vinegar_vs_molasses` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At a repair bay, a tap releases vinegar from a tank.

**Context2:** At a repair bay, a tap releases molasses from a tank.

**Target1:** The outlet spurts freely.

**Target2:** The outlet drips sluggishly.

Review: 11w / 11w; 4w / 4w. Repair-bay tap contrast between vinegar vs molasses.

### FP02e (skill=`liquid_viscosity_and_flow_rate` | sub=`dripping_and_draining_through_openings` | `ladle_orange_juice_vs_corn_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** By a field cooler, Dana raises a ladle from orange juice.

**Context2:** By a field cooler, Dana raises a ladle from corn syrup.

**Target1:** The rim clears within seconds.

**Target2:** The rim leaves sticky threads.

Review: 11w / 11w; 5w / 5w. Field-cooler ladle dripping contrast between orange juice vs corn syrup.

### FP02f (skill=`liquid_viscosity_and_flow_rate` | sub=`dripping_and_draining_through_openings` | `funnels_apple_juice_vs_paint_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** In matched funnels, the left holds apple juice and the right holds wet paint.

**Context2:** In matched funnels, the right holds apple juice and the left holds wet paint.

**Target1:** The left spout finishes first.

**Target2:** The right spout finishes first.

Review: 14w / 14w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting apple juice vs wet paint; parent for converse `FP02i`.

### FP02g (skill=`liquid_viscosity_and_flow_rate` | sub=`dripping_and_draining_through_openings` | `funnel_broth_vs_honey` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/8, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP02a` | parent=`FP02a`)

**Context1:** Owen ladles clear broth into a narrow kitchen funnel.

**Context2:** Owen ladles honey into a narrow kitchen funnel.

**Target1:** The funnel drains rapidly.

**Target2:** The funnel backs up.

Review: 9w / 8w; 4w / 4w. Matched synonym-predicate twin of `FP02a` replacing `pours` with `ladles`.

### FP02h (skill=`liquid_viscosity_and_flow_rate` | sub=`dripping_and_draining_through_openings` | `dipstick_water_vs_motor_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/9, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP02b` | parent=`FP02b`)

**Context1:** A worker lifts a dipstick out of water.

**Context2:** A worker lifts a dipstick out of motor oil.

**Target1:** The drops do not hang long.

**Target2:** The drops do not fall fast.

Review: 8w / 9w; 6w / 6w. Matched negated-target twin of `FP02b` with zero negation words in either context.

### FP02i (skill=`liquid_viscosity_and_flow_rate` | sub=`dripping_and_draining_through_openings` | `funnels_apple_juice_vs_paint_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP02f` | parent=`FP02f`)

**Context1:** In matched funnels, the left holds apple juice and the right holds wet paint.

**Context2:** In matched funnels, the right holds apple juice and the left holds wet paint.

**Target1:** The right spout lags behind.

**Target2:** The left spout lags behind.

Review: 14w / 14w; 5w / 5w. Matched converse-polarity twin of `FP02f` querying which spout finishes slower.

### FP03a (skill=`liquid_viscosity_and_flow_rate` | sub=`spreading_across_surfaces_and_slopes` | `counter_water_vs_honey` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Toby drops a spoonful of water onto a flat counter.

**Context2:** Toby drops a spoonful of honey onto a flat counter.

**Target1:** The puddle fans out wide.

**Target2:** The puddle bunches up high.

Review: 10w / 10w; 5w / 5w. Household counter spreading contrast between water vs honey; parent for `FP03g`.

### FP03b (skill=`liquid_viscosity_and_flow_rate` | sub=`spreading_across_surfaces_and_slopes` | `stone_vinegar_vs_molasses` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** On a slanted stone, Mila splashes vinegar near the top.

**Context2:** On a slanted stone, Mila splashes molasses near the top.

**Target1:** The streak races down the slope.

**Target2:** The streak crawls down the slope.

Review: 10w / 10w; 6w / 6w. Slanted stone runoff contrast between vinegar vs molasses; zero context negation, parent for `FP03h`.

### FP03c (skill=`liquid_viscosity_and_flow_rate` | sub=`spreading_across_surfaces_and_slopes` | `bench_alcohol_vs_wet_paint` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Across a level workbench, a splash of rubbing alcohol lands.

**Context2:** Across a level workbench, a splash of wet paint lands.

**Target1:** The spill flattens outward rapidly.

**Target2:** The spill mounds upward thickly.

Review: 10w / 10w; 5w / 5w. Level workbench spreading contrast between rubbing alcohol vs wet paint; parent for past-tense `FP03i`.

### FP03d (skill=`liquid_viscosity_and_flow_rate` | sub=`spreading_across_surfaces_and_slopes` | `curb_ramp_coffee_vs_motor_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Down a curb ramp, black coffee spills from a cup.

**Context2:** Down a curb ramp, motor oil spills from a cup.

**Target1:** The runoff streaks toward the gutter.

**Target2:** The runoff inches along the ramp.

Review: 10w / 10w; 6w / 6w. Curb-ramp flow contrast between black coffee vs motor oil.

### FP03e (skill=`liquid_viscosity_and_flow_rate` | sub=`spreading_across_surfaces_and_slopes` | `bench_choc_milk_vs_corn_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** On a sloped bench, chocolate milk lands near the crest.

**Context2:** On a sloped bench, corn syrup lands near the crest.

**Target1:** The drop speeds toward the edge.

**Target2:** The drop lags near the crest.

Review: 10w / 10w; 6w / 6w. Sloped-bench contrast between chocolate milk vs corn syrup.

### FP03f (skill=`liquid_viscosity_and_flow_rate` | sub=`spreading_across_surfaces_and_slopes` | `plank_milk_vs_cooking_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** On a tilted plank, the left blot is milk and the right blot is cooking oil.

**Context2:** On a tilted plank, the right blot is milk and the left blot is cooking oil.

**Target1:** The left blot reaches bottom first.

**Target2:** The right blot reaches bottom first.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting milk vs cooking oil down a plank; parent for `FP03j`.

### FP03g (skill=`liquid_viscosity_and_flow_rate` | sub=`spreading_across_surfaces_and_slopes` | `counter_water_vs_honey` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP03a` | parent=`FP03a`)

**Context1:** Toby spills a spoonful of water onto a flat counter.

**Context2:** Toby spills a spoonful of honey onto a flat counter.

**Target1:** The puddle fans out wide.

**Target2:** The puddle bunches up high.

Review: 10w / 10w; 5w / 5w. Matched synonym-predicate twin of `FP03a` replacing `drops` with `spills`.

### FP03h (skill=`liquid_viscosity_and_flow_rate` | sub=`spreading_across_surfaces_and_slopes` | `stone_vinegar_vs_molasses` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP03b` | parent=`FP03b`)

**Context1:** On a slanted stone, Mila splashes vinegar near the top.

**Context2:** On a slanted stone, Mila splashes molasses near the top.

**Target1:** The streak does not crawl slowly.

**Target2:** The streak does not race downward.

Review: 10w / 10w; 6w / 6w. Matched negated-target twin of `FP03b` with zero negation words in either context.

### FP03i (skill=`liquid_viscosity_and_flow_rate` | sub=`spreading_across_surfaces_and_slopes` | `bench_alcohol_vs_wet_paint` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP03c` | parent=`FP03c`)

**Context1:** Across a level workbench, a splash of rubbing alcohol landed.

**Context2:** Across a level workbench, a splash of wet paint landed.

**Target1:** The spill flattened outward rapidly.

**Target2:** The spill mounded upward thickly.

Review: 10w / 10w; 5w / 5w. Matched past-tense twin of `FP03c`.

### FP03j (skill=`liquid_viscosity_and_flow_rate` | sub=`spreading_across_surfaces_and_slopes` | `plank_milk_vs_cooking_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP03f` | parent=`FP03f`)

**Context1:** On a tilted plank, the left blot is milk and the right blot is cooking oil.

**Context2:** On a tilted plank, the right blot is milk and the left blot is cooking oil.

**Target1:** The right blot trails behind.

**Target2:** The left blot trails behind.

Review: 16w / 16w; 5w / 5w. Matched converse-polarity twin of `FP03f` querying the slower liquid.

### FP04a (skill=`liquid_viscosity_and_flow_rate` | sub=`reverse_viscosity_from_flow_speed` | `jar_pour_runny_vs_thick_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`anonymous_substance`)

**Context1:** A clear liquid in the jar gushes out immediately.

**Context2:** A clear liquid in the jar inches out sluggishly.

**Target1:** The jar holds a runny liquid.

**Target2:** The jar holds a thick liquid.

Review: 9w / 9w; 6w / 6w. Direct anonymous-liquid reverse diagnosis from pour speed; parent for `FP04h`.

### FP04b (skill=`liquid_viscosity_and_flow_rate` | sub=`reverse_viscosity_from_flow_speed` | `curb_slope_water_vs_oil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** On a sloped curb, a spilled liquid darts downward fast.

**Context2:** On a sloped curb, a spilled liquid oozes downward slowly.

**Target1:** The puddle consists of water.

**Target2:** The puddle consists of motor oil.

Review: 10w / 10w; 5w / 6w. Reverse substance diagnosis from curb-slope flow speed; parent for past-tense `FP04i`.

### FP04c (skill=`liquid_viscosity_and_flow_rate` | sub=`reverse_viscosity_from_flow_speed` | `spoon_drips_juice_vs_honey_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** From a lifted spoon, the liquid sheds quick light drops.

**Context2:** From a lifted spoon, the liquid stretches long slow strands.

**Target1:** The spoon carries apple juice.

**Target2:** The spoon carries honey.

Review: 10w / 10w; 5w / 4w. Reverse substance diagnosis from dripping vs strand stretching.

### FP04d (skill=`liquid_viscosity_and_flow_rate` | sub=`reverse_viscosity_from_flow_speed` | `funnel_drain_viscosity_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`anonymous_substance`)

**Context1:** Inside a narrow funnel, the liquid drains through briskly.

**Context2:** Inside a narrow funnel, the liquid trickles through slowly.

**Target1:** The fluid shows low viscosity.

**Target2:** The fluid shows high viscosity.

Review: 9w / 9w; 5w / 5w. Reverse viscosity-property diagnosis from funnel drain rate.

### FP04e (skill=`liquid_viscosity_and_flow_rate` | sub=`reverse_viscosity_from_flow_speed` | `bench_spread_vinegar_vs_molasses_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Dropped onto a flat bench, the liquid fans out wide.

**Context2:** Dropped onto a flat bench, the liquid mounds up tall.

**Target1:** The splash comes from vinegar.

**Target2:** The splash comes from molasses.

Review: 10w / 10w; 5w / 5w. Reverse substance diagnosis from flat spreading vs mounding.

### FP04f (skill=`liquid_viscosity_and_flow_rate` | sub=`reverse_viscosity_from_flow_speed` | `jugs_iced_tea_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`binding_control` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Tipped equally, the left jug pours briskly and the right jug oozes slowly.

**Context2:** Tipped equally, the right jug pours briskly and the left jug oozes slowly.

**Target1:** The left jug stores iced tea.

**Target2:** The right jug stores iced tea.

Review: 13w / 13w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which jug holds thin iced tea; parent for `FP04g`.

### FP04g (skill=`liquid_viscosity_and_flow_rate` | sub=`reverse_viscosity_from_flow_speed` | `jugs_iced_tea_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP04f` | parent=`FP04f`)

**Context1:** Tipped equally, the right jug oozes slowly and the left jug pours briskly.

**Context2:** Tipped equally, the left jug oozes slowly and the right jug pours briskly.

**Target1:** The left jug stores iced tea.

**Target2:** The right jug stores iced tea.

Review: 13w / 13w; 6w / 6w. Strict mention-order twin of `FP04f`, preserving every word while naming the slow jug first.

### FP04h (skill=`liquid_viscosity_and_flow_rate` | sub=`reverse_viscosity_from_flow_speed` | `jar_pour_runny_vs_thick_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`liquid` | material_evidence=`anonymous_substance` | matched=`FP04a` | parent=`FP04a`)

**Context1:** A clear liquid in the jar gushes out immediately.

**Context2:** A clear liquid in the jar inches out sluggishly.

**Target1:** The jar contains a watery fluid.

**Target2:** The jar contains a syrupy fluid.

Review: 9w / 9w; 6w / 6w. Matched target-synonym twin of `FP04a` holding contexts fixed.

### FP04i (skill=`liquid_viscosity_and_flow_rate` | sub=`reverse_viscosity_from_flow_speed` | `curb_slope_water_vs_oil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/6 | control=`tense` | tense=`past` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP04b` | parent=`FP04b`)

**Context1:** On a sloped curb, a spilled liquid darted downward fast.

**Context2:** On a sloped curb, a spilled liquid oozed downward slowly.

**Target1:** The puddle consisted of water.

**Target2:** The puddle consisted of motor oil.

Review: 10w / 10w; 5w / 6w. Matched past-tense twin of `FP04b`.

### FP05a (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_chilled_syrup_and_honey` | `bottle_warm_vs_chilled_honey` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:7/7, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Clara squeezes warm honey from a bottle.

**Context2:** Clara squeezes chilled honey from a bottle.

**Target1:** The honey streams out easily.

**Target2:** The honey creeps out stiffly.

Review: 7w / 7w; 5w / 5w. Household squeeze-bottle contrast between warm vs chilled honey; parent for passive `FP05h`.

### FP05b (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_chilled_syrup_and_honey` | `pancakes_warm_vs_cold_maple_syrup` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At camp, Ben pours warm maple syrup over pancakes.

**Context2:** At camp, Ben pours cold maple syrup over pancakes.

**Target1:** The syrup spreads across quickly.

**Target2:** The syrup bunches up thickly.

Review: 9w / 9w; 5w / 5w. Camp breakfast contrast between warm vs cold maple syrup; parent for `FP05i`.

### FP05c (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_chilled_syrup_and_honey` | `cup_heated_vs_chilled_molasses` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A baker tips heated molasses from a measuring cup.

**Context2:** A baker tips refrigerated molasses from a measuring cup.

**Target1:** The cup empties rapidly.

**Target2:** The cup drains sluggishly.

Review: 9w / 9w; 4w / 4w. Bakery measuring-cup contrast between heated vs refrigerated molasses.

### FP05d (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_chilled_syrup_and_honey` | `truck_warm_vs_chilled_corn_syrup` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Inside a food truck, a cook ladles warm corn syrup.

**Context2:** Inside a food truck, a cook ladles chilled corn syrup.

**Target1:** The ladle sheds thin drops.

**Target2:** The ladle pulls heavy ribbons.

Review: 10w / 10w; 5w / 5w. Food-truck ladle contrast between warm vs chilled corn syrup.

### FP05e (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_chilled_syrup_and_honey` | `stand_heated_vs_cold_honey` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At a snack stand, Luis tips heated honey onto waffles.

**Context2:** At a snack stand, Luis tips cold honey onto waffles.

**Target1:** The glaze rushes over every ridge.

**Target2:** The glaze oozes over each ridge.

Review: 10w / 10w; 6w / 6w. Snack-stand waffle pour contrasting heated vs cold honey.

### FP05f (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_chilled_syrup_and_honey` | `jars_warm_vs_cold_molasses_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Tilted equally, the left jar holds warm molasses and the right jar holds cold molasses.

**Context2:** Tilted equally, the right jar holds warm molasses and the left jar holds cold molasses.

**Target1:** The left jar pours faster.

**Target2:** The right jar pours faster.

Review: 15w / 15w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting warm vs cold molasses; parent for `FP05g`.

### FP05g (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_chilled_syrup_and_honey` | `jars_warm_vs_cold_molasses_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP05f` | parent=`FP05f`)

**Context1:** Tilted equally, the right jar holds cold molasses and the left jar holds warm molasses.

**Context2:** Tilted equally, the left jar holds cold molasses and the right jar holds warm molasses.

**Target1:** The left jar pours faster.

**Target2:** The right jar pours faster.

Review: 15w / 15w; 5w / 5w. Strict mention-order twin of `FP05f`, preserving every word while naming cold molasses first.

### FP05h (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_chilled_syrup_and_honey` | `bottle_warm_vs_chilled_honey` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP05a` | parent=`FP05a`)

**Context1:** Warm honey is squeezed from a bottle by Clara.

**Context2:** Chilled honey is squeezed from a bottle by Clara.

**Target1:** The honey streams out easily.

**Target2:** The honey creeps out stiffly.

Review: 9w / 9w; 5w / 5w. Matched passive-voice twin of `FP05a` holding targets fixed.

### FP05i (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_chilled_syrup_and_honey` | `pancakes_warm_vs_cold_maple_syrup` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP05b` | parent=`FP05b`)

**Context1:** At camp, Ben pours warm maple syrup over pancakes.

**Context2:** At camp, Ben pours cold maple syrup over pancakes.

**Target1:** The syrup runs across briskly.

**Target2:** The syrup piles up thickly.

Review: 9w / 9w; 5w / 5w. Matched target-synonym twin of `FP05b` holding contexts fixed.

### FP06a (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_cold_oil_and_thick_fluids` | `funnel_warm_vs_cold_motor_oil` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A mechanic drains warm motor oil through a funnel.

**Context2:** A mechanic drains cold motor oil through a funnel.

**Target1:** The funnel clears rapidly.

**Target2:** The funnel trickles sluggishly.

Review: 9w / 9w; 4w / 4w. Garage funnel drain contrasting warm vs cold motor oil; parent for `FP06g`.

### FP06b (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_cold_oil_and_thick_fluids` | `skillet_warm_vs_chilled_cooking_oil` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Ava tilts warm cooking oil across a wide skillet.

**Context2:** Ava tilts chilled cooking oil across a wide skillet.

**Target1:** The oil glides across swiftly.

**Target2:** The oil crawls across sluggishly.

Review: 9w / 9w; 5w / 5w. Skillet-tilting contrast between warm vs chilled cooking oil; zero context negation, parent for `FP06h`.

### FP06c (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_cold_oil_and_thick_fluids` | `garage_pump_warm_vs_cold_motor_oil` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At a bus garage, a pump moves warm motor oil.

**Context2:** At a bus garage, a pump moves cold motor oil.

**Target1:** The line flows with ease.

**Target2:** The line strains under drag.

Review: 10w / 10w; 5w / 5w. Bus-garage pump line contrast between warm vs cold motor oil.

### FP06d (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_cold_oil_and_thick_fluids` | `stove_warm_vs_cold_cooking_oil` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:4/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** By a camp stove, Omar pours warm cooking oil.

**Context2:** By a camp stove, Omar pours cold cooking oil.

**Target1:** The bottle gushes smoothly.

**Target2:** The bottle dribbles sluggishly.

Review: 9w / 9w; 4w / 4w. Camp-stove bottle pour contrasting warm vs cold cooking oil.

### FP06e (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_cold_oil_and_thick_fluids` | `track_warm_vs_cold_motor_oil` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Beside the track, Eva tips warm motor oil from a jug.

**Context2:** Beside the track, Eva tips cold motor oil from a jug.

**Target1:** The spout shoots a thin stream.

**Target2:** The spout hangs a thick strand.

Review: 11w / 11w; 6w / 6w. Trackside jug pour contrasting warm vs cold motor oil.

### FP06f (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_cold_oil_and_thick_fluids` | `spouts_warm_vs_chilled_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** In matched spouts, the left drains warm cooking oil and the right drains chilled cooking oil.

**Context2:** In matched spouts, the right drains warm cooking oil and the left drains chilled cooking oil.

**Target1:** The left spout finishes first.

**Target2:** The right spout finishes first.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting warm vs chilled cooking oil; parent for converse `FP06i`.

### FP06g (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_cold_oil_and_thick_fluids` | `funnel_warm_vs_cold_motor_oil` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP06a` | parent=`FP06a`)

**Context1:** A mechanic pours warm motor oil through a funnel.

**Context2:** A mechanic pours cold motor oil through a funnel.

**Target1:** The funnel clears rapidly.

**Target2:** The funnel trickles sluggishly.

Review: 9w / 9w; 4w / 4w. Matched synonym-predicate twin of `FP06a` replacing `drains` with `pours`.

### FP06h (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_cold_oil_and_thick_fluids` | `skillet_warm_vs_chilled_cooking_oil` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP06b` | parent=`FP06b`)

**Context1:** Ava tilts warm cooking oil across a wide skillet.

**Context2:** Ava tilts chilled cooking oil across a wide skillet.

**Target1:** The oil does not drag slowly.

**Target2:** The oil does not glide swiftly.

Review: 9w / 9w; 6w / 6w. Matched negated-target twin of `FP06b` with zero negation words in either context.

### FP06i (skill=`temperature_thinning_and_clinging_flow` | sub=`warm_vs_cold_oil_and_thick_fluids` | `spouts_warm_vs_chilled_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP06f` | parent=`FP06f`)

**Context1:** In matched spouts, the left drains warm cooking oil and the right drains chilled cooking oil.

**Context2:** In matched spouts, the right drains warm cooking oil and the left drains chilled cooking oil.

**Target1:** The right spout lags behind.

**Target2:** The left spout lags behind.

Review: 16w / 16w; 5w / 5w. Matched converse-polarity twin of `FP06f` querying the slower spout.

### FP07a (skill=`temperature_thinning_and_clinging_flow` | sub=`wall_clinging_and_draining_coatings` | `jar_walls_water_vs_honey` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Hana dumps water out of a tall jar.

**Context2:** Hana dumps honey out of a tall jar.

**Target1:** The inner walls drain nearly clear.

**Target2:** The inner walls stay thickly coated.

Review: 8w / 8w; 6w / 6w. Household jar drainage contrast between water vs honey; parent for `FP07g`.

### FP07b (skill=`temperature_thinning_and_clinging_flow` | sub=`wall_clinging_and_draining_coatings` | `bucket_alcohol_vs_wet_paint` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A painter swirls rubbing alcohol inside a bucket and pours.

**Context2:** A painter swirls wet paint inside a bucket and pours.

**Target1:** The sides leave a faint sheen.

**Target2:** The sides keep a thick coat.

Review: 10w / 10w; 6w / 6w. Paint-bucket wall-clinging contrast between rubbing alcohol vs wet paint; zero context negation, parent for `FP07h`.

### FP07c (skill=`temperature_thinning_and_clinging_flow` | sub=`wall_clinging_and_draining_coatings` | `canteen_vinegar_vs_maple_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** By a creek, Leo tips vinegar out of a canteen.

**Context2:** By a creek, Leo tips maple syrup out of a canteen.

**Target1:** The liquid runs right off.

**Target2:** The liquid sticks along the wall.

Review: 10w / 11w; 5w / 6w. Creekside canteen wall-residue contrast between vinegar vs maple syrup; parent for past-tense `FP07i`.

### FP07d (skill=`temperature_thinning_and_clinging_flow` | sub=`wall_clinging_and_draining_coatings` | `pan_water_vs_motor_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At a service pit, a mechanic drains water from a pan.

**Context2:** At a service pit, a mechanic drains motor oil from a pan.

**Target1:** The pan sheds light droplets.

**Target2:** The pan retains oily residue.

Review: 11w / 12w; 5w / 5w. Service-pit drain-pan contrast between water vs motor oil.

### FP07e (skill=`temperature_thinning_and_clinging_flow` | sub=`wall_clinging_and_draining_coatings` | `bottle_apple_juice_vs_corn_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** After practice, Mia empties apple juice from a squeeze bottle.

**Context2:** After practice, Mia empties corn syrup from a squeeze bottle.

**Target1:** The residue slips off fast.

**Target2:** The residue hangs on long.

Review: 10w / 10w; 5w / 5w. Practice-bottle drainage contrast between apple juice vs corn syrup.

### FP07f (skill=`temperature_thinning_and_clinging_flow` | sub=`wall_clinging_and_draining_coatings` | `bowls_iced_tea_vs_molasses_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Swirled and emptied, the left bowl held iced tea and the right bowl held molasses.

**Context2:** Swirled and emptied, the right bowl held iced tea and the left bowl held molasses.

**Target1:** The right bowl carries heavy trails.

**Target2:** The left bowl carries heavy trails.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting iced tea vs molasses residue; parent for converse `FP07j`.

### FP07g (skill=`temperature_thinning_and_clinging_flow` | sub=`wall_clinging_and_draining_coatings` | `jar_walls_water_vs_honey` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP07a` | parent=`FP07a`)

**Context1:** Hana empties water out of a tall jar.

**Context2:** Hana empties honey out of a tall jar.

**Target1:** The inner walls drain nearly clear.

**Target2:** The inner walls stay thickly coated.

Review: 8w / 8w; 6w / 6w. Matched synonym-predicate twin of `FP07a` replacing `dumps` with `empties`.

### FP07h (skill=`temperature_thinning_and_clinging_flow` | sub=`wall_clinging_and_draining_coatings` | `bucket_alcohol_vs_wet_paint` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:7/7 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP07b` | parent=`FP07b`)

**Context1:** A painter swirls rubbing alcohol inside a bucket and pours.

**Context2:** A painter swirls wet paint inside a bucket and pours.

**Target1:** The sides do not hold thick streaks.

**Target2:** The sides do not turn nearly clean.

Review: 10w / 10w; 7w / 7w. Matched negated-target twin of `FP07b` with zero negation words in either context.

### FP07i (skill=`temperature_thinning_and_clinging_flow` | sub=`wall_clinging_and_draining_coatings` | `canteen_vinegar_vs_maple_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/6 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP07c` | parent=`FP07c`)

**Context1:** By a creek, Leo tipped vinegar out of a canteen.

**Context2:** By a creek, Leo tipped maple syrup out of a canteen.

**Target1:** The liquid ran right off.

**Target2:** The liquid stuck along the wall.

Review: 10w / 11w; 5w / 6w. Matched past-tense twin of `FP07c`.

### FP07j (skill=`temperature_thinning_and_clinging_flow` | sub=`wall_clinging_and_draining_coatings` | `bowls_iced_tea_vs_molasses_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP07f` | parent=`FP07f`)

**Context1:** Swirled and emptied, the left bowl held iced tea and the right bowl held molasses.

**Context2:** Swirled and emptied, the right bowl held iced tea and the left bowl held molasses.

**Target1:** The left bowl looks nearly clean.

**Target2:** The right bowl looks nearly clean.

Review: 15w / 15w; 6w / 6w. Matched converse-polarity twin of `FP07f` querying the clean-draining bowl.

### FP08a (skill=`temperature_thinning_and_clinging_flow` | sub=`reverse_temperature_or_coating_diagnosis` | `plate_maple_syrup_temp_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Tipped over a plate, the maple syrup streams out effortlessly.

**Context2:** Tipped over a plate, the maple syrup creeps out stiffly.

**Target1:** The maple syrup started out warm.

**Target2:** The maple syrup started out cold.

Review: 10w / 10w; 6w / 6w. Reverse temperature diagnosis from maple syrup pour speed; parent for `FP08h`.

### FP08b (skill=`temperature_thinning_and_clinging_flow` | sub=`reverse_temperature_or_coating_diagnosis` | `funnel_motor_oil_temp_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Drained through a funnel, the motor oil clears in seconds.

**Context2:** Drained through a funnel, the motor oil trickles for minutes.

**Target1:** The motor oil stays warm inside.

**Target2:** The motor oil stays cold inside.

Review: 10w / 10w; 6w / 6w. Reverse temperature diagnosis from motor oil drain time; parent for past-tense `FP08i`.

### FP08c (skill=`temperature_thinning_and_clinging_flow` | sub=`reverse_temperature_or_coating_diagnosis` | `jar_wall_water_vs_corn_syrup_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:4/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Emptied from a tall jar, a clear liquid leaves clean walls.

**Context2:** Emptied from a tall jar, a clear liquid coats every wall.

**Target1:** The jar held water.

**Target2:** The jar held corn syrup.

Review: 11w / 11w; 4w / 5w. Reverse substance diagnosis from clean vs coated jar walls.

### FP08d (skill=`temperature_thinning_and_clinging_flow` | sub=`reverse_temperature_or_coating_diagnosis` | `tin_alcohol_vs_wet_paint_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Poured from a tin, the liquid leaves only light drops inside.

**Context2:** Poured from a tin, the liquid leaves heavy clinging streaks inside.

**Target1:** The tin contained rubbing alcohol.

**Target2:** The tin contained wet paint.

Review: 11w / 11w; 5w / 5w. Reverse substance diagnosis from light drops vs clinging streaks.

### FP08e (skill=`temperature_thinning_and_clinging_flow` | sub=`reverse_temperature_or_coating_diagnosis` | `cup_wall_viscosity_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`anonymous_substance`)

**Context1:** Swirled inside a cup, the liquid runs straight back down.

**Context2:** Swirled inside a cup, the liquid clings along every side.

**Target1:** The fluid shows low viscosity.

**Target2:** The fluid shows high viscosity.

Review: 10w / 10w; 5w / 5w. Reverse viscosity diagnosis from clean runback vs wall clinging.

### FP08f (skill=`temperature_thinning_and_clinging_flow` | sub=`reverse_temperature_or_coating_diagnosis` | `jars_warm_honey_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Pouring honey equally, the left jar streams briskly and the right jar oozes slowly.

**Context2:** Pouring honey equally, the right jar streams briskly and the left jar oozes slowly.

**Target1:** The left jar keeps warm honey.

**Target2:** The right jar keeps warm honey.

Review: 14w / 14w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which jar holds warm honey; parent for `FP08g`.

### FP08g (skill=`temperature_thinning_and_clinging_flow` | sub=`reverse_temperature_or_coating_diagnosis` | `jars_warm_honey_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP08f` | parent=`FP08f`)

**Context1:** Pouring honey equally, the right jar oozes slowly and the left jar streams briskly.

**Context2:** Pouring honey equally, the left jar oozes slowly and the right jar streams briskly.

**Target1:** The left jar keeps warm honey.

**Target2:** The right jar keeps warm honey.

Review: 14w / 14w; 6w / 6w. Strict mention-order twin of `FP08f`, preserving every word while naming the cold slow jar first.

### FP08h (skill=`temperature_thinning_and_clinging_flow` | sub=`reverse_temperature_or_coating_diagnosis` | `plate_maple_syrup_temp_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP08a` | parent=`FP08a`)

**Context1:** Tipped over a plate, the maple syrup streams out effortlessly.

**Context2:** Tipped over a plate, the maple syrup creeps out stiffly.

**Target1:** The maple syrup was heated first.

**Target2:** The maple syrup was chilled first.

Review: 10w / 10w; 6w / 6w. Matched target-synonym twin of `FP08a` holding contexts fixed.

### FP08i (skill=`temperature_thinning_and_clinging_flow` | sub=`reverse_temperature_or_coating_diagnosis` | `funnel_motor_oil_temp_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP08b` | parent=`FP08b`)

**Context1:** Drained through a funnel, the motor oil cleared in seconds.

**Context2:** Drained through a funnel, the motor oil trickled for minutes.

**Target1:** The motor oil stayed warm inside.

**Target2:** The motor oil stayed cold inside.

Review: 10w / 10w; 6w / 6w. Matched past-tense twin of `FP08b`.

### FP09a (skill=`granular_pouring_clumping_and_jamming` | sub=`coarse_bridging_vs_fine_pouring` | `funnel_salt_vs_dried_beans` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Noah pours table salt into an open narrow funnel.

**Context2:** Noah pours dried beans into an open narrow funnel.

**Target1:** The grains stream straight through.

**Target2:** The pieces wedge tight inside.

Review: 9w / 9w; 5w / 5w. Household funnel contrast between fine table salt vs coarse dried beans; parent for passive `FP09h`.

### FP09b (skill=`granular_pouring_clumping_and_jamming` | sub=`coarse_bridging_vs_fine_pouring` | `spout_sawdust_vs_wood_chips` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** A carpenter feeds sawdust down an open slim spout.

**Context2:** A carpenter feeds wood chips down an open slim spout.

**Target1:** The load slides out steadily.

**Target2:** The load jams across the neck.

Review: 9w / 10w; 5w / 6w. Workshop spout contrast between sawdust vs coarse wood chips; parent for `FP09i`.

### FP09c (skill=`granular_pouring_clumping_and_jamming` | sub=`coarse_bridging_vs_fine_pouring` | `feeder_cornmeal_vs_popcorn_kernels` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:4/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Along a trail, Kate pours cornmeal into an open narrow feeder.

**Context2:** Along a trail, Kate pours popcorn kernels into an open narrow feeder.

**Target1:** The feeder runs smoothly.

**Target2:** The feeder stalls tight.

Review: 11w / 12w; 4w / 4w. Trail feeder contrast between fine cornmeal vs coarse popcorn kernels.

### FP09d (skill=`granular_pouring_clumping_and_jamming` | sub=`coarse_bridging_vs_fine_pouring` | `chute_dry_sand_vs_gravel` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Beside a curb, a crew feeds dry sand into an open narrow chute.

**Context2:** Beside a curb, a crew feeds gravel into an open narrow chute.

**Target1:** The chute drains at once.

**Target2:** The chute clogs near the tip.

Review: 13w / 12w; 5w / 6w. Curbside chute contrast between dry sand vs gravel.

### FP09e (skill=`granular_pouring_clumping_and_jamming` | sub=`coarse_bridging_vs_fine_pouring` | `nozzle_chalk_dust_vs_plastic_beads` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** On a field, Ravi shakes chalk dust through an open small nozzle.

**Context2:** On a field, Ravi shakes plastic beads through an open small nozzle.

**Target1:** The nozzle puffs out freely.

**Target2:** The nozzle blocks inside quickly.

Review: 12w / 12w; 5w / 5w. Field-marker nozzle contrast between chalk dust vs plastic beads.

### FP09f (skill=`granular_pouring_clumping_and_jamming` | sub=`coarse_bridging_vs_fine_pouring` | `funnels_sugar_vs_lentils_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Through open narrow funnels, the left gets granulated sugar and the right gets dried lentils.

**Context2:** Through open narrow funnels, the right gets granulated sugar and the left gets dried lentils.

**Target1:** The left funnel clears first.

**Target2:** The right funnel clears first.

Review: 15w / 15w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting granulated sugar vs dried lentils; parent for `FP09g`.

### FP09g (skill=`granular_pouring_clumping_and_jamming` | sub=`coarse_bridging_vs_fine_pouring` | `funnels_sugar_vs_lentils_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP09f` | parent=`FP09f`)

**Context1:** Through open narrow funnels, the right gets dried lentils and the left gets granulated sugar.

**Context2:** Through open narrow funnels, the left gets dried lentils and the right gets granulated sugar.

**Target1:** The left funnel clears first.

**Target2:** The right funnel clears first.

Review: 15w / 15w; 5w / 5w. Strict mention-order twin of `FP09f`, preserving every word while naming dried lentils first.

### FP09h (skill=`granular_pouring_clumping_and_jamming` | sub=`coarse_bridging_vs_fine_pouring` | `funnel_salt_vs_dried_beans` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP09a` | parent=`FP09a`)

**Context1:** Table salt is poured into an open narrow funnel by Noah.

**Context2:** Dried beans are poured into an open narrow funnel by Noah.

**Target1:** The grains stream straight through.

**Target2:** The pieces wedge tight inside.

Review: 11w / 11w; 5w / 5w. Matched passive-voice twin of `FP09a` holding targets fixed.

### FP09i (skill=`granular_pouring_clumping_and_jamming` | sub=`coarse_bridging_vs_fine_pouring` | `spout_sawdust_vs_wood_chips` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP09b` | parent=`FP09b`)

**Context1:** A carpenter feeds sawdust down an open slim spout.

**Context2:** A carpenter feeds wood chips down an open slim spout.

**Target1:** The load drops out freely.

**Target2:** The load locks across the neck.

Review: 9w / 10w; 5w / 6w. Matched target-synonym twin of `FP09b` holding contexts fixed.

### FP10a (skill=`granular_pouring_clumping_and_jamming` | sub=`damp_clumping_vs_dry_free_flow` | `shaker_dry_vs_damp_salt` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Zoe shakes dry table salt from an open shaker.

**Context2:** Zoe shakes damp table salt from an open shaker.

**Target1:** The salt sprinkles out evenly.

**Target2:** The salt clumps behind the holes.

Review: 9w / 9w; 5w / 6w. Household salt-shaker contrast between dry vs damp table salt; parent for `FP10g`.

### FP10b (skill=`granular_pouring_clumping_and_jamming` | sub=`damp_clumping_vs_dry_free_flow` | `scoop_dry_vs_damp_flour` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** A baker tips dry flour from a narrow scoop.

**Context2:** A baker tips damp flour from a narrow scoop.

**Target1:** The powder falls in loose clouds.

**Target2:** The powder sticks inside the scoop.

Review: 9w / 9w; 6w / 6w. Bakery scoop contrast between dry vs damp flour; zero context negation, parent for `FP10h`.

### FP10c (skill=`granular_pouring_clumping_and_jamming` | sub=`damp_clumping_vs_dry_free_flow` | `funnel_dry_vs_damp_sand` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Near a sandbox, Iris pours dry sand through an open funnel.

**Context2:** Near a sandbox, Iris pours damp sand through an open funnel.

**Target1:** The grains rush through the tip.

**Target2:** The clumps pack inside the cone.

Review: 11w / 11w; 6w / 6w. Sandbox funnel contrast between dry vs damp sand.

### FP10d (skill=`granular_pouring_clumping_and_jamming` | sub=`damp_clumping_vs_dry_free_flow` | `sifter_dry_vs_damp_cocoa` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Inside a cafe van, Hugo spoons dry cocoa powder through a sifter.

**Context2:** Inside a cafe van, Hugo spoons damp cocoa powder through a sifter.

**Target1:** The dust drops steadily below.

**Target2:** The paste crusts across the screen.

Review: 12w / 12w; 5w / 6w. Cafe-van sifter contrast between dry vs damp cocoa powder.

### FP10e (skill=`granular_pouring_clumping_and_jamming` | sub=`damp_clumping_vs_dry_free_flow` | `spout_dry_vs_damp_baking_soda` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** At a camp table, Finn tilts dry baking soda from an open spout.

**Context2:** At a camp table, Finn tilts damp baking soda from an open spout.

**Target1:** The powder streams out smoothly.

**Target2:** The lumps hang inside the spout.

Review: 13w / 13w; 5w / 6w. Camp-table contrast between dry vs damp baking soda.

### FP10f (skill=`granular_pouring_clumping_and_jamming` | sub=`damp_clumping_vs_dry_free_flow` | `jars_dry_vs_damp_sugar_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Shaken equally, the left jar holds dry powdered sugar and the right jar holds damp powdered sugar.

**Context2:** Shaken equally, the right jar holds dry powdered sugar and the left jar holds damp powdered sugar.

**Target1:** The left jar empties faster.

**Target2:** The right jar empties faster.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting dry vs damp powdered sugar; parent for converse `FP10i`.

### FP10g (skill=`granular_pouring_clumping_and_jamming` | sub=`damp_clumping_vs_dry_free_flow` | `shaker_dry_vs_damp_salt` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP10a` | parent=`FP10a`)

**Context1:** Zoe tips dry table salt from an open shaker.

**Context2:** Zoe tips damp table salt from an open shaker.

**Target1:** The salt sprinkles out evenly.

**Target2:** The salt clumps behind the holes.

Review: 9w / 9w; 5w / 6w. Matched synonym-predicate twin of `FP10a` replacing `shakes` with `tips`.

### FP10h (skill=`granular_pouring_clumping_and_jamming` | sub=`damp_clumping_vs_dry_free_flow` | `scoop_dry_vs_damp_flour` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP10b` | parent=`FP10b`)

**Context1:** A baker tips dry flour from a narrow scoop.

**Context2:** A baker tips damp flour from a narrow scoop.

**Target1:** The powder does not stick inside.

**Target2:** The powder does not fall loose.

Review: 9w / 9w; 6w / 6w. Matched negated-target twin of `FP10b` with zero negation words in either context.

### FP10i (skill=`granular_pouring_clumping_and_jamming` | sub=`damp_clumping_vs_dry_free_flow` | `jars_dry_vs_damp_sugar_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP10f` | parent=`FP10f`)

**Context1:** Shaken equally, the left jar holds dry powdered sugar and the right jar holds damp powdered sugar.

**Context2:** Shaken equally, the right jar holds dry powdered sugar and the left jar holds damp powdered sugar.

**Target1:** The right jar clogs up.

**Target2:** The left jar clogs up.

Review: 17w / 17w; 5w / 5w. Matched converse-polarity twin of `FP10f` querying the clumped jar.

### FP11a (skill=`granular_pouring_clumping_and_jamming` | sub=`breaking_jams_by_tapping_and_shaking` | `funnel_lentils_tap_vs_still` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Dried lentils wedge in an open funnel, so Theo taps the side.

**Context2:** Dried lentils wedge in an open funnel, so Theo leaves it still.

**Target1:** The arch breaks and flow resumes.

**Target2:** The jam holds tight in place.

Review: 12w / 12w; 6w / 6w. Household funnel unjamming contrast between tapping vs leaving still; parent for `FP11g`.

### FP11b (skill=`granular_pouring_clumping_and_jamming` | sub=`breaking_jams_by_tapping_and_shaking` | `hopper_wood_chips_shake_vs_watch` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Wood chips bridge inside an open hopper, and Sara shakes the frame.

**Context2:** Wood chips bridge inside an open hopper, and Sara watches the frame.

**Target1:** The chips spill downward again.

**Target2:** The chips stay locked overhead.

Review: 12w / 12w; 5w / 5w. Workshop hopper unjamming contrast between shaking vs watching; zero context negation, parent for `FP11h`.

### FP11c (skill=`granular_pouring_clumping_and_jamming` | sub=`breaking_jams_by_tapping_and_shaking` | `bottle_dry_rice_jiggle_vs_steady` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Dry rice jams inside an open trail bottle, so Jude jiggles the neck.

**Context2:** Dry rice jams inside an open trail bottle, so Jude holds it steady.

**Target1:** The grains loosen and pour out.

**Target2:** The grains remain wedged tight.

Review: 13w / 13w; 6w / 5w. Trail-bottle unjamming contrast between jiggling vs holding steady; parent for past-tense `FP11i`.

### FP11d (skill=`granular_pouring_clumping_and_jamming` | sub=`breaking_jams_by_tapping_and_shaking` | `chute_gravel_thump_vs_still` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Gravel bridges in an open truck chute, so a driver thumps the wall.

**Context2:** Gravel bridges in an open truck chute, so a driver stands still nearby.

**Target1:** The stones tumble out below.

**Target2:** The stones cling firmly above.

Review: 13w / 13w; 5w / 5w. Truck-chute unjamming contrast between thumping vs standing still.

### FP11e (skill=`granular_pouring_clumping_and_jamming` | sub=`breaking_jams_by_tapping_and_shaking` | `dispenser_kernels_rap_vs_wait` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Popcorn kernels stall inside an open dispenser, so Rosa raps the chute.

**Context2:** Popcorn kernels stall inside an open dispenser, so Rosa waits quietly nearby.

**Target1:** The kernels drop into motion.

**Target2:** The kernels freeze inside the neck.

Review: 12w / 12w; 5w / 6w. Dispenser unjamming contrast between rapping vs waiting quietly.

### FP11f (skill=`granular_pouring_clumping_and_jamming` | sub=`breaking_jams_by_tapping_and_shaking` | `funnels_beads_tap_vs_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Both open funnels jam with plastic beads; Kyle taps the left and leaves the right still.

**Context2:** Both open funnels jam with plastic beads; Kyle taps the right and leaves the left still.

**Target1:** The left funnel clears first.

**Target2:** The right funnel clears first.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting tapped vs untouched jammed funnel; parent for converse `FP11j`.

### FP11g (skill=`granular_pouring_clumping_and_jamming` | sub=`breaking_jams_by_tapping_and_shaking` | `funnel_lentils_tap_vs_still` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP11a` | parent=`FP11a`)

**Context1:** Dried lentils wedge in an open funnel, so Theo knocks the side.

**Context2:** Dried lentils wedge in an open funnel, so Theo leaves it still.

**Target1:** The arch breaks and flow resumes.

**Target2:** The jam holds tight in place.

Review: 12w / 12w; 6w / 6w. Matched synonym-predicate twin of `FP11a` replacing `taps` with `knocks`.

### FP11h (skill=`granular_pouring_clumping_and_jamming` | sub=`breaking_jams_by_tapping_and_shaking` | `hopper_wood_chips_shake_vs_watch` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP11b` | parent=`FP11b`)

**Context1:** Wood chips bridge inside an open hopper, and Sara shakes the frame.

**Context2:** Wood chips bridge inside an open hopper, and Sara watches the frame.

**Target1:** The chips do not stay locked.

**Target2:** The chips do not spill downward.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `FP11b` with zero negation words in either context.

### FP11i (skill=`granular_pouring_clumping_and_jamming` | sub=`breaking_jams_by_tapping_and_shaking` | `bottle_dry_rice_jiggle_vs_steady` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/5 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP11c` | parent=`FP11c`)

**Context1:** Dry rice jammed inside an open trail bottle, so Jude jiggled the neck.

**Context2:** Dry rice jammed inside an open trail bottle, so Jude held it steady.

**Target1:** The grains loosened and poured out.

**Target2:** The grains remained wedged tight.

Review: 13w / 13w; 6w / 5w. Matched past-tense twin of `FP11c`.

### FP11j (skill=`granular_pouring_clumping_and_jamming` | sub=`breaking_jams_by_tapping_and_shaking` | `funnels_beads_tap_vs_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP11f` | parent=`FP11f`)

**Context1:** Both open funnels jam with plastic beads; Kyle taps the left and leaves the right still.

**Context2:** Both open funnels jam with plastic beads; Kyle taps the right and leaves the left still.

**Target1:** The right funnel stays jammed.

**Target2:** The left funnel stays jammed.

Review: 16w / 16w; 5w / 5w. Matched converse-polarity twin of `FP11f` querying the still-jammed funnel.

### FP12a (skill=`granular_pouring_clumping_and_jamming` | sub=`reverse_granular_flow_and_jam_diagnosis` | `shaker_salt_dry_vs_damp_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Shaken from an open cap, the table salt rains down evenly.

**Context2:** Shaken from an open cap, the table salt packs behind the holes.

**Target1:** The table salt feels dry.

**Target2:** The table salt feels damp.

Review: 11w / 12w; 5w / 5w. Reverse moisture diagnosis from shaker flow vs packing; parent for `FP12h`.

### FP12b (skill=`granular_pouring_clumping_and_jamming` | sub=`reverse_granular_flow_and_jam_diagnosis` | `chute_sand_vs_gravel_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Poured into an open narrow chute, the load streams smoothly out.

**Context2:** Poured into an open narrow chute, the load wedges tight inside.

**Target1:** The chute carries dry sand.

**Target2:** The chute carries gravel.

Review: 11w / 11w; 5w / 4w. Reverse substance diagnosis from open-chute flow vs bridging; parent for past-tense `FP12i`.

### FP12c (skill=`granular_pouring_clumping_and_jamming` | sub=`reverse_granular_flow_and_jam_diagnosis` | `feeder_cornmeal_vs_kernels_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:4/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Tipped through an open narrow feeder, the load pours out smoothly.

**Context2:** Tipped through an open narrow feeder, the load arches across the neck.

**Target1:** The feeder holds cornmeal.

**Target2:** The feeder holds popcorn kernels.

Review: 11w / 12w; 4w / 5w. Reverse substance diagnosis from open-feeder flow vs arching.

### FP12d (skill=`granular_pouring_clumping_and_jamming` | sub=`reverse_granular_flow_and_jam_diagnosis` | `spout_sawdust_vs_wood_chips_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:4/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Fed through an open slim spout, the bits slide through steadily.

**Context2:** Fed through an open slim spout, the bits lock across the mouth.

**Target1:** The bin stores sawdust.

**Target2:** The bin stores wood chips.

Review: 11w / 12w; 4w / 5w. Reverse substance diagnosis from open-spout sliding vs locking.

### FP12e (skill=`granular_pouring_clumping_and_jamming` | sub=`reverse_granular_flow_and_jam_diagnosis` | `funnel_fine_vs_coarse_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`anonymous_substance`)

**Context1:** Dropped down an open narrow funnel, the dry pieces stream right through.

**Context2:** Dropped down an open narrow funnel, the dry pieces bridge and stop.

**Target1:** The batch contains fine grains.

**Target2:** The batch contains coarse chunks.

Review: 12w / 12w; 5w / 5w. Reverse grain-size diagnosis from open-funnel flow vs bridging.

### FP12f (skill=`granular_pouring_clumping_and_jamming` | sub=`reverse_granular_flow_and_jam_diagnosis` | `scoops_cornstarch_dry_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Tipping open scoops of cornstarch, the left pours loose and the right clings in lumps.

**Context2:** Tipping open scoops of cornstarch, the right pours loose and the left clings in lumps.

**Target1:** The left scoop keeps dry cornstarch.

**Target2:** The right scoop keeps dry cornstarch.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which scoop holds dry cornstarch; parent for `FP12g`.

### FP12g (skill=`granular_pouring_clumping_and_jamming` | sub=`reverse_granular_flow_and_jam_diagnosis` | `scoops_cornstarch_dry_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP12f` | parent=`FP12f`)

**Context1:** Tipping open scoops of cornstarch, the right clings in lumps and the left pours loose.

**Context2:** Tipping open scoops of cornstarch, the left clings in lumps and the right pours loose.

**Target1:** The left scoop keeps dry cornstarch.

**Target2:** The right scoop keeps dry cornstarch.

Review: 15w / 15w; 6w / 6w. Strict mention-order twin of `FP12f`, preserving every word while naming the clumped scoop first.

### FP12h (skill=`granular_pouring_clumping_and_jamming` | sub=`reverse_granular_flow_and_jam_diagnosis` | `shaker_salt_dry_vs_damp_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP12a` | parent=`FP12a`)

**Context1:** Shaken from an open cap, the table salt rains down evenly.

**Context2:** Shaken from an open cap, the table salt packs behind the holes.

**Target1:** The table salt contains dry grains.

**Target2:** The table salt contains damp clumps.

Review: 11w / 12w; 6w / 6w. Matched target-synonym twin of `FP12a` holding contexts fixed.

### FP12i (skill=`granular_pouring_clumping_and_jamming` | sub=`reverse_granular_flow_and_jam_diagnosis` | `chute_sand_vs_gravel_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/4 | control=`tense` | tense=`past` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP12b` | parent=`FP12b`)

**Context1:** Poured into an open narrow chute, the load streamed smoothly out.

**Context2:** Poured into an open narrow chute, the load wedged tight inside.

**Target1:** The chute carried dry sand.

**Target2:** The chute carried gravel.

Review: 11w / 11w; 5w / 4w. Matched past-tense twin of `FP12b`.

### FP13a (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `spout_color_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | grid=`FP13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`FP13b`)

**Context1:** Tipped equally, the left spout pours clear water and the right spout pours dark molasses.

**Context2:** Tipped equally, the right spout pours clear water and the left spout pours dark molasses.

**Target1:** The left spout drains faster.

**Target2:** The right spout drains faster.

Review: 15w / 15w; 5w / 5w. Grid `FP13` aligned cell (`clear` aligns with faster flow, `dark` with slower), correct entity first; parent for `FP13i`.

### FP13b (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `spout_color_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance` | grid=`FP13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`FP13a`)

**Context1:** Tipped equally, the left spout pours dark black coffee and the right spout pours clear corn syrup.

**Context2:** Tipped equally, the right spout pours dark black coffee and the left spout pours clear corn syrup.

**Target1:** The left spout drains faster.

**Target2:** The right spout drains faster.

Review: 17w / 17w; 5w / 5w. Grid `FP13` conflicting cell (`dark` conflicts with faster flow, `clear` with slower), correct entity first; parent for `FP13j`.

### FP13c (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `tile_black_ink_vs_pale_honey` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/8, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Nadia tips dark black ink down a tilted tile.

**Context2:** Nadia tips pale honey down a tilted tile.

**Target1:** The streak gushes downward.

**Target2:** The streak creeps downward.

Review: 9w / 8w; 4w / 4w. Conflicting dissociation contrasting dark runny black ink vs pale honey; parent for passive `FP13k`.

### FP13d (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `slab_muddy_water_vs_corn_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Liam pours cloudy muddy water onto a slanted slab.

**Context2:** Liam pours clear corn syrup onto a slanted slab.

**Target1:** The liquid rushes down the slab.

**Target2:** The liquid crawls down the slab.

Review: 9w / 9w; 6w / 6w. Conflicting dissociation contrasting cloudy muddy water vs clear corn syrup; parent for `FP13l`.

### FP13e (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `tray_choc_milk_vs_pale_honey` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Beside the bleachers, Priya drops dark chocolate milk onto a flat tray.

**Context2:** Beside the bleachers, Priya drops pale honey onto a flat tray.

**Target1:** The spill splashes wide immediately.

**Target2:** The spill oozes outward slowly.

Review: 12w / 11w; 5w / 5w. Conflicting dissociation contrasting dark chocolate milk vs pale honey spreading.

### FP13f (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `funnel_cranberry_vs_cooking_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At a stand, Gavin feeds deep cranberry juice through an open funnel.

**Context2:** At a stand, Gavin feeds pale cooking oil through an open funnel.

**Target1:** The funnel clears within seconds.

**Target2:** The funnel drags for minutes.

Review: 12w / 12w; 5w / 5w. Conflicting dissociation contrasting deep cranberry juice vs pale cooking oil.

### FP13g (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `ladle_cloudy_orange_vs_corn_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Tessa lifts a ladle dipped in cloudy orange juice.

**Context2:** Tessa lifts a ladle dipped in clear corn syrup.

**Target1:** The ladle sheds drops briskly.

**Target2:** The ladle hangs heavy strands.

Review: 9w / 9w; 5w / 5w. Conflicting dissociation contrasting cloudy orange juice vs clear corn syrup dripping.

### FP13h (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `bench_opaque_milk_vs_maple_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** On a sloped camp bench, opaque milk hits the crest.

**Context2:** On a sloped camp bench, golden maple syrup hits the crest.

**Target1:** The drop races toward bottom.

**Target2:** The drop lags near top.

Review: 10w / 11w; 5w / 5w. Conflicting dissociation contrasting opaque milk vs golden maple syrup.

### FP13i (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `spout_color_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | grid=`FP13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`FP13a` | parent=`FP13a`)

**Context1:** Tipped equally, the right spout pours dark molasses and the left spout pours clear water.

**Context2:** Tipped equally, the left spout pours dark molasses and the right spout pours clear water.

**Target1:** The left spout drains faster.

**Target2:** The right spout drains faster.

Review: 15w / 15w; 5w / 5w. Grid `FP13` aligned cell, correct entity second.

### FP13j (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `spout_color_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance` | grid=`FP13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`FP13b` | parent=`FP13b`)

**Context1:** Tipped equally, the right spout pours clear corn syrup and the left spout pours dark black coffee.

**Context2:** Tipped equally, the left spout pours clear corn syrup and the right spout pours dark black coffee.

**Target1:** The left spout drains faster.

**Target2:** The right spout drains faster.

Review: 17w / 17w; 5w / 5w. Grid `FP13` conflicting cell, correct entity second.

### FP13k (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `tile_black_ink_vs_pale_honey` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:4/4 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP13c` | parent=`FP13c`)

**Context1:** Dark black ink is tipped down a tilted tile by Nadia.

**Context2:** Pale honey is tipped down a tilted tile by Nadia.

**Target1:** The streak gushes downward.

**Target2:** The streak creeps downward.

Review: 11w / 10w; 4w / 4w. Matched passive-voice twin of `FP13c` holding targets fixed.

### FP13l (skill=`flow_and_clogging_dissociation` | sub=`dark_or_cloudy_vs_flow_speed` | `slab_muddy_water_vs_corn_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP13d` | parent=`FP13d`)

**Context1:** Liam spills cloudy muddy water onto a slanted slab.

**Context2:** Liam spills clear corn syrup onto a slanted slab.

**Target1:** The liquid rushes down the slab.

**Target2:** The liquid crawls down the slab.

Review: 9w / 9w; 6w / 6w. Matched synonym-predicate twin of `FP13d` replacing `pours` with `spills`.

### FP14a (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `funnel_alcohol_vs_slick_motor_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Diego pours rubbing alcohol into an open narrow funnel.

**Context2:** Diego pours slick motor oil into an open narrow funnel.

**Target1:** The funnel empties briskly.

**Target2:** The funnel trickles sluggishly.

Review: 9w / 10w; 4w / 4w. Conflicting dissociation contrasting non-oily rubbing alcohol vs slick motor oil; parent for `FP14i`.

### FP14b (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `spout_rough_sand_vs_smooth_beads` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Near a court, Cora pours rough dry sand into an open slim spout.

**Context2:** Near a court, Cora pours smooth plastic beads into an open slim spout.

**Target1:** The load streams right through.

**Target2:** The load wedges inside fast.

Review: 13w / 13w; 5w / 5w. Conflicting granular dissociation contrasting rough dry sand vs smooth plastic beads; zero context negation, parent for `FP14j`.

### FP14c (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `tray_broth_vs_slick_cooking_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** On a tilted tray, clear broth splashes near the top.

**Context2:** On a tilted tray, slick cooking oil splashes near the top.

**Target1:** The runoff speeds down the tray.

**Target2:** The runoff crawls down the tray.

Review: 10w / 11w; 6w / 6w. Conflicting liquid dissociation contrasting clear broth vs slick cooking oil; parent for past-tense `FP14l`.

### FP14d (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `chute_gritty_sawdust_vs_smooth_beans` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** A joiner feeds gritty sawdust down an open narrow chute.

**Context2:** A joiner feeds smooth dried beans down an open narrow chute.

**Target1:** The chute slides freely.

**Target2:** The chute jams tight.

Review: 10w / 11w; 4w / 4w. Conflicting granular dissociation contrasting gritty sawdust vs smooth dried beans.

### FP14e (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `plate_vinegar_vs_slick_motor_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At a bus bay, Malik drops vinegar onto a level plate.

**Context2:** At a bus bay, Malik drops slick motor oil onto a level plate.

**Target1:** The puddle fans out wide.

**Target2:** The puddle mounds up slowly.

Review: 11w / 13w; 5w / 5w. Conflicting liquid dissociation contrasting vinegar vs slick motor oil spreading.

### FP14f (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `feeder_rough_cornmeal_vs_smooth_kernels` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Along a trail, Elena pours rough cornmeal into an open narrow feeder.

**Context2:** Along a trail, Elena pours smooth popcorn kernels into an open narrow feeder.

**Target1:** The feeder pours steadily.

**Target2:** The feeder locks inside.

Review: 12w / 13w; 4w / 4w. Conflicting granular dissociation contrasting rough cornmeal vs smooth popcorn kernels.

### FP14g (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `tap_apple_juice_vs_slick_cooking_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At a picnic table, Jonah opens a tap holding apple juice.

**Context2:** At a picnic table, Jonah opens a tap holding slick cooking oil.

**Target1:** The spout spurts rapidly.

**Target2:** The spout drips sluggishly.

Review: 11w / 12w; 4w / 4w. Conflicting liquid dissociation contrasting apple juice vs slick cooking oil.

### FP14h (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `spouts_gritty_salt_vs_smooth_lentils_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Through open slim spouts, the left gets gritty table salt and the right gets smooth dried lentils.

**Context2:** Through open slim spouts, the right gets gritty table salt and the left gets smooth dried lentils.

**Target1:** The left spout clears first.

**Target2:** The right spout clears first.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting gritty table salt vs smooth dried lentils; parent for converse `FP14k`.

### FP14i (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `funnel_alcohol_vs_slick_motor_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP14a` | parent=`FP14a`)

**Context1:** Diego pours rubbing alcohol into an open narrow funnel.

**Context2:** Diego pours slick motor oil into an open narrow funnel.

**Target1:** The funnel clears rapidly.

**Target2:** The funnel drips sluggishly.

Review: 9w / 10w; 4w / 4w. Matched target-synonym twin of `FP14a` holding contexts fixed.

### FP14j (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `spout_rough_sand_vs_smooth_beads` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP14b` | parent=`FP14b`)

**Context1:** Near a court, Cora pours rough dry sand into an open slim spout.

**Context2:** Near a court, Cora pours smooth plastic beads into an open slim spout.

**Target1:** The load does not wedge inside.

**Target2:** The load does not stream through.

Review: 13w / 13w; 6w / 6w. Matched negated-target twin of `FP14b` with zero negation words in either context.

### FP14k (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `spouts_gritty_salt_vs_smooth_lentils_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP14h` | parent=`FP14h`)

**Context1:** Through open slim spouts, the left gets gritty table salt and the right gets smooth dried lentils.

**Context2:** Through open slim spouts, the right gets gritty table salt and the left gets smooth dried lentils.

**Target1:** The right spout stalls tight.

**Target2:** The left spout stalls tight.

Review: 17w / 17w; 5w / 5w. Matched converse-polarity twin of `FP14h` querying the jammed spout.

### FP14l (skill=`flow_and_clogging_dissociation` | sub=`smooth_or_slick_cue_vs_flow_and_jamming` | `tray_broth_vs_slick_cooking_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP14c` | parent=`FP14c`)

**Context1:** On a tilted tray, clear broth splashed near the top.

**Context2:** On a tilted tray, slick cooking oil splashed near the top.

**Target1:** The runoff sped down the tray.

**Target2:** The runoff crawled down the tray.

Review: 10w / 11w; 6w / 6w. Matched past-tense twin of `FP14c`.

### FP15a (skill=`flow_and_clogging_dissociation` | sub=`fine_damp_clumping_vs_dry_pouring` | `shaker_dry_sand_vs_damp_flour` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Amara shakes coarse dry sand from an open wide shaker.

**Context2:** Amara shakes fine damp flour from an open wide shaker.

**Target1:** The grains sprinkle out steadily.

**Target2:** The clumps clog the holes.

Review: 10w / 10w; 5w / 5w. Conflicting dissociation contrasting coarse dry sand vs fine damp flour; parent for `FP15i`.

### FP15b (skill=`flow_and_clogging_dissociation` | sub=`fine_damp_clumping_vs_dry_pouring` | `funnel_dry_sugar_vs_damp_soda` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Caleb pours coarse granulated sugar down an open wide funnel.

**Context2:** Caleb pours fine damp baking soda down an open wide funnel.

**Target1:** The load rushes through smoothly.

**Target2:** The load packs inside tightly.

Review: 10w / 11w; 5w / 5w. Conflicting dissociation contrasting coarse granulated sugar vs fine damp baking soda; zero context negation, parent for `FP15j`.

### FP15c (skill=`flow_and_clogging_dissociation` | sub=`fine_damp_clumping_vs_dry_pouring` | `scoop_dry_cornmeal_vs_damp_sugar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** At a booth, Sylvie tips dry cornmeal from a wide scoop.

**Context2:** At a booth, Sylvie tips fine damp powdered sugar from a wide scoop.

**Target1:** The scoop drops loose grains.

**Target2:** The scoop sticks with clumps.

Review: 11w / 13w; 5w / 5w. Conflicting dissociation contrasting dry cornmeal vs fine damp powdered sugar; parent for past-tense `FP15k`.

### FP15d (skill=`flow_and_clogging_dissociation` | sub=`fine_damp_clumping_vs_dry_pouring` | `sifter_coffee_grounds_vs_damp_cocoa` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** In a coffee cart, Devon spoons dry coffee grounds through a sifter.

**Context2:** In a coffee cart, Devon spoons fine damp cocoa powder through a sifter.

**Target1:** The batch slides through freely.

**Target2:** The batch crusts across quickly.

Review: 12w / 13w; 5w / 5w. Conflicting dissociation contrasting dry coffee grounds vs fine damp cocoa powder.

### FP15e (skill=`flow_and_clogging_dissociation` | sub=`fine_damp_clumping_vs_dry_pouring` | `spout_breadcrumbs_vs_damp_cornstarch` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** From an open spout, dry breadcrumbs tip over a bowl.

**Context2:** From an open spout, fine damp cornstarch tips over a bowl.

**Target1:** The spout pours out evenly.

**Target2:** The spout hangs with paste.

Review: 10w / 11w; 5w / 5w. Conflicting dissociation contrasting dry breadcrumbs vs fine damp cornstarch.

### FP15f (skill=`flow_and_clogging_dissociation` | sub=`fine_damp_clumping_vs_dry_pouring` | `nozzle_sawdust_vs_damp_chalk_dust` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/15, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** By a track, a coach shakes dry sawdust through an open wide nozzle.

**Context2:** By a track, a coach shakes fine damp chalk dust through an open wide nozzle.

**Target1:** The load falls in streams.

**Target2:** The load bunches in lumps.

Review: 13w / 15w; 5w / 5w. Conflicting dissociation contrasting dry sawdust vs fine damp chalk dust.

### FP15g (skill=`flow_and_clogging_dissociation` | sub=`fine_damp_clumping_vs_dry_pouring` | `bottle_dry_rice_vs_damp_salt` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** At camp, a hiker tips dry rice from an open wide bottle.

**Context2:** At camp, a hiker tips fine damp table salt from an open wide bottle.

**Target1:** The grains tumble out easily.

**Target2:** The clumps cling inside firmly.

Review: 12w / 14w; 5w / 5w. Conflicting dissociation contrasting dry rice vs fine damp table salt.

### FP15h (skill=`flow_and_clogging_dissociation` | sub=`fine_damp_clumping_vs_dry_pouring` | `jars_cornmeal_vs_damp_cinnamon_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Shaken equally, the left jar holds dry cornmeal and the right jar holds fine damp ground cinnamon.

**Context2:** Shaken equally, the right jar holds dry cornmeal and the left jar holds fine damp ground cinnamon.

**Target1:** The left jar empties first.

**Target2:** The right jar empties first.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting dry cornmeal vs fine damp ground cinnamon.

### FP15i (skill=`flow_and_clogging_dissociation` | sub=`fine_damp_clumping_vs_dry_pouring` | `shaker_dry_sand_vs_damp_flour` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP15a` | parent=`FP15a`)

**Context1:** Amara tips coarse dry sand from an open wide shaker.

**Context2:** Amara tips fine damp flour from an open wide shaker.

**Target1:** The grains sprinkle out steadily.

**Target2:** The clumps clog the holes.

Review: 10w / 10w; 5w / 5w. Matched synonym-predicate twin of `FP15a` replacing `shakes` with `tips`.

### FP15j (skill=`flow_and_clogging_dissociation` | sub=`fine_damp_clumping_vs_dry_pouring` | `funnel_dry_sugar_vs_damp_soda` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP15b` | parent=`FP15b`)

**Context1:** Caleb pours coarse granulated sugar down an open wide funnel.

**Context2:** Caleb pours fine damp baking soda down an open wide funnel.

**Target1:** The load does not pack inside.

**Target2:** The load does not rush through.

Review: 10w / 11w; 6w / 6w. Matched negated-target twin of `FP15b` with zero negation words in either context.

### FP15k (skill=`flow_and_clogging_dissociation` | sub=`fine_damp_clumping_vs_dry_pouring` | `scoop_dry_cornmeal_vs_damp_sugar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/13, T:5/5 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance` | matched=`FP15c` | parent=`FP15c`)

**Context1:** At a booth, Sylvie tipped dry cornmeal from a wide scoop.

**Context2:** At a booth, Sylvie tipped fine damp powdered sugar from a wide scoop.

**Target1:** The scoop dropped loose grains.

**Target2:** The scoop stuck with clumps.

Review: 11w / 13w; 5w / 5w. Matched past-tense twin of `FP15c`.

### FP16a (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `bottle_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | grid=`FP16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`FP16b`)

**Context1:** Through matched spouts, the large left bottle pours water and the small right bottle pours molasses.

**Context2:** Through matched spouts, the large right bottle pours water and the small left bottle pours molasses.

**Target1:** The left bottle flows faster.

**Target2:** The right bottle flows faster.

Review: 16w / 16w; 5w / 5w. Grid `FP16` aligned cell (`large` aligns with faster flow, `small` with slower), correct entity first; parent for `FP16i`.

### FP16b (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `bottle_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | grid=`FP16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`FP16a`)

**Context1:** Through matched spouts, the small left bottle pours warm honey and the large right bottle pours cold honey.

**Context2:** Through matched spouts, the small right bottle pours warm honey and the large left bottle pours cold honey.

**Target1:** The left bottle flows faster.

**Target2:** The right bottle flows faster.

Review: 18w / 18w; 5w / 5w. Grid `FP16` conflicting cell (`small` conflicts with faster flow, `large` with slower), correct entity first; parent for `FP16j`.

### FP16c (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `cup_vs_jug_juice_vs_corn_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Through a matched spout, a small cup pours apple juice.

**Context2:** Through a matched spout, a huge jug pours corn syrup.

**Target1:** The spout gushes briskly.

**Target2:** The spout oozes slowly.

Review: 10w / 10w; 4w / 4w. Conflicting dissociation contrasting small cup of apple juice vs huge jug of corn syrup; parent for `FP16k`.

### FP16d (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `can_vs_drum_warm_vs_cold_oil` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Through a matched valve, a small can drains warm motor oil.

**Context2:** Through a matched valve, a large drum drains cold motor oil.

**Target1:** The valve drains rapidly.

**Target2:** The valve trickles sluggishly.

Review: 11w / 11w; 4w / 4w. Conflicting dissociation contrasting small can of warm motor oil vs large drum of cold motor oil.

### FP16e (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `flask_vs_vat_vinegar_vs_paint` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** From a matched tap, a small flask releases vinegar.

**Context2:** From a matched tap, a large vat releases wet paint.

**Target1:** The tap spurts immediately.

**Target2:** The tap creeps slowly.

Review: 9w / 10w; 4w / 4w. Conflicting dissociation contrasting small flask of vinegar vs large vat of wet paint.

### FP16f (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `pouch_vs_jug_warm_vs_cold_syrup` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Out of a matched nozzle, a small squeeze pouch pours warm maple syrup.

**Context2:** Out of a matched nozzle, a large jug pours cold maple syrup.

**Target1:** The nozzle streams smoothly.

**Target2:** The nozzle drags sluggishly.

Review: 13w / 12w; 4w / 4w. Conflicting dissociation contrasting small pouch of warm maple syrup vs large jug of cold maple syrup.

### FP16g (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `mug_vs_pitcher_tea_vs_molasses` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Tipped through a matched lip, a small mug pours iced tea.

**Context2:** Tipped through a matched lip, a huge pitcher pours molasses.

**Target1:** The pour rushes out fast.

**Target2:** The pour crawls out slowly.

Review: 11w / 10w; 5w / 5w. Conflicting dissociation contrasting small mug of iced tea vs huge pitcher of molasses.

### FP16h (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `jugs_size_warm_vs_cold_molasses_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Through matched spouts, the small left jug pours warm molasses and the large right jug pours cold molasses.

**Context2:** Through matched spouts, the small right jug pours warm molasses and the large left jug pours cold molasses.

**Target1:** The left jug clears faster.

**Target2:** The right jug clears faster.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting small warm vs large cold molasses; parent for converse `FP16l`.

### FP16i (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `bottle_size_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | supplement=`grid_mention_order` | grid=`FP16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`FP16a` | parent=`FP16a`)

**Context1:** Through matched spouts, the small right bottle pours molasses and the large left bottle pours water.

**Context2:** Through matched spouts, the small left bottle pours molasses and the large right bottle pours water.

**Target1:** The left bottle flows faster.

**Target2:** The right bottle flows faster.

Review: 16w / 16w; 5w / 5w. Grid `FP16` aligned cell, correct entity second.

### FP16j (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `bottle_size_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | supplement=`grid_mention_order` | grid=`FP16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`FP16b` | parent=`FP16b`)

**Context1:** Through matched spouts, the large right bottle pours cold honey and the small left bottle pours warm honey.

**Context2:** Through matched spouts, the large left bottle pours cold honey and the small right bottle pours warm honey.

**Target1:** The left bottle flows faster.

**Target2:** The right bottle flows faster.

Review: 18w / 18w; 5w / 5w. Grid `FP16` conflicting cell, correct entity second.

### FP16k (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `cup_vs_jug_juice_vs_corn_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP16c` | parent=`FP16c`)

**Context1:** Through a matched spout, a small cup pours apple juice.

**Context2:** Through a matched spout, a huge jug pours corn syrup.

**Target1:** The spout shoots briskly.

**Target2:** The spout creeps slowly.

Review: 10w / 10w; 4w / 4w. Matched target-synonym twin of `FP16c` holding contexts fixed.

### FP16l (skill=`flow_and_clogging_dissociation` | sub=`vessel_size_vs_viscosity_and_warming` | `jugs_size_warm_vs_cold_molasses_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`FP16h` | parent=`FP16h`)

**Context1:** Through matched spouts, the small left jug pours warm molasses and the large right jug pours cold molasses.

**Context2:** Through matched spouts, the small right jug pours warm molasses and the large left jug pours cold molasses.

**Target1:** The right jug lags behind.

**Target2:** The left jug lags behind.

Review: 18w / 18w; 5w / 5w. Matched converse-polarity twin of `FP16h` querying the slower jug.
