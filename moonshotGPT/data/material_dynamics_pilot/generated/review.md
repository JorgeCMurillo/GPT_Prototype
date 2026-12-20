# Material dynamics (combined release)

Compiled release `material_dynamics_v0_1` containing **806 pairs** across **5 families**, **20 skills**, **80 sub-scenarios**, and **536 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `flow_pouring_and_clogging` | `liquid_viscosity_and_flow_rate` | 4 | 24 | 37 (24 + 13) | 5.00% |
| `flow_pouring_and_clogging` | `temperature_thinning_and_clinging_flow` | 4 | 24 | 37 (24 + 13) | 5.00% |
| `flow_pouring_and_clogging` | `granular_pouring_clumping_and_jamming` | 4 | 24 | 37 (24 + 13) | 5.00% |
| `flow_pouring_and_clogging` | `flow_and_clogging_dissociation` | 4 | 32 | 47 (32 + 15) | 5.00% |
| `mixing_dissolving_and_settling` | `solubility_in_water` | 4 | 24 | 37 (24 + 13) | 5.00% |
| `mixing_dissolving_and_settling` | `dissolution_rate_factors` | 4 | 24 | 37 (24 + 13) | 5.00% |
| `mixing_dissolving_and_settling` | `liquid_miscibility_and_suspension_settling` | 4 | 24 | 37 (24 + 13) | 5.00% |
| `mixing_dissolving_and_settling` | `mixing_and_settling_dissociation` | 4 | 24 | 39 (24 + 15) | 5.00% |
| `thermal_conduction_and_heat_response` | `solid_thermal_conduction_and_handles` | 4 | 24 | 37 (24 + 13) | 5.00% |
| `thermal_conduction_and_heat_response` | `conductive_cooling_and_contact_melt` | 4 | 24 | 37 (24 + 13) | 5.00% |
| `thermal_conduction_and_heat_response` | `material_softening_melting_and_heat_resistance` | 4 | 24 | 37 (24 + 13) | 5.00% |
| `thermal_conduction_and_heat_response` | `thermal_material_dissociation` | 4 | 24 | 39 (24 + 15) | 5.00% |
| `drying_curing_and_environmental_aging` | `drying_curing_and_hardening` | 4 | 24 | 37 (24 + 13) | 5.00% |
| `drying_curing_and_environmental_aging` | `rusting_and_moisture_corrosion` | 4 | 24 | 37 (24 + 13) | 5.00% |
| `drying_curing_and_environmental_aging` | `moisture_swelling_warping_and_uv_aging` | 4 | 32 | 45 (32 + 13) | 5.00% |
| `drying_curing_and_environmental_aging` | `aging_and_curing_dissociation` | 4 | 32 | 47 (32 + 15) | 5.00% |
| `combustion_charring_and_fire_resistance` | `flammable_vs_fireproof_solids` | 4 | 32 | 45 (32 + 13) | 5.00% |
| `combustion_charring_and_fire_resistance` | `combustible_vs_nonflammable_fluids_and_gases` | 4 | 32 | 45 (32 + 13) | 5.00% |
| `combustion_charring_and_fire_resistance` | `oxygen_supply_smothering_and_moisture_effects` | 4 | 32 | 45 (32 + 13) | 5.00% |
| `combustion_charring_and_fire_resistance` | `combustion_and_fire_dissociation` | 4 | 32 | 47 (32 + 15) | 5.00% |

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

## Family: `mixing_dissolving_and_settling` (96 scenes, 150 pairs)

### MS01a (skill=`solubility_in_water` | sub=`soluble_solids_vanishing_in_water` | `bowl_table_salt_vs_dry_sand` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya stirs table salt into a bowl of water.

**Context2:** Maya stirs dry sand into a bowl of water.

**Target1:** The crystals vanish into clear water.

**Target2:** The grains remain visible below.

Review: 9w / 9w; 6w / 5w. Household bowl contrast between table salt vs dry sand in water; parent for passive `MS01h`.

### MS01b (skill=`solubility_in_water` | sub=`soluble_solids_vanishing_in_water` | `bottle_drink_mix_vs_chalk_dust` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** After soccer, Leo shakes drink mix into a bottle of water.

**Context2:** After soccer, Leo shakes chalk dust into a bottle of water.

**Target1:** The powder dissolves uniformly.

**Target2:** The specks linger undissolved.

Review: 11w / 11w; 4w / 4w. Sports bottle contrast between drink mix vs chalk dust; parent for `MS01i`.

### MS01c (skill=`solubility_in_water` | sub=`soluble_solids_vanishing_in_water` | `mug_instant_coffee_vs_sawdust` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:4/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Priya swirls instant coffee into a mug of water.

**Context2:** At camp, Priya swirls sawdust into a mug of water.

**Target1:** The granules disappear completely.

**Target2:** The flakes stay solid inside.

Review: 11w / 10w; 4w / 5w. Camp mug contrast between instant coffee vs sawdust.

### MS01d (skill=`solubility_in_water` | sub=`soluble_solids_vanishing_in_water` | `pail_baking_soda_vs_gravel` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In a pail of water, a cleaner stirs baking soda.

**Context2:** In a pail of water, a cleaner stirs gravel.

**Target1:** The scoop clears into solution.

**Target2:** The pieces rattle at bottom.

Review: 10w / 9w; 5w / 5w. Utility pail contrast between baking soda vs gravel.

### MS01e (skill=`solubility_in_water` | sub=`soluble_solids_vanishing_in_water` | `jug_brown_sugar_vs_coffee_grounds` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At a market stall, Omar whisks brown sugar into a jug of water.

**Context2:** At a market stall, Omar whisks coffee grounds into a jug of water.

**Target1:** The batch blends away evenly.

**Target2:** The grit settles out visibly.

Review: 13w / 13w; 5w / 5w. Market-stall jug contrast between brown sugar vs coffee grounds.

### MS01f (skill=`solubility_in_water` | sub=`soluble_solids_vanishing_in_water` | `tubs_bath_salts_vs_beads_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stirred equally in water, the left tub holds bath salts and the right tub holds plastic beads.

**Context2:** Stirred equally in water, the right tub holds bath salts and the left tub holds plastic beads.

**Target1:** The left tub turns smooth.

**Target2:** The right tub turns smooth.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting bath salts vs plastic beads; parent for `MS01g`.

### MS01g (skill=`solubility_in_water` | sub=`soluble_solids_vanishing_in_water` | `tubs_bath_salts_vs_beads_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS01f` | parent=`MS01f`)

**Context1:** Stirred equally in water, the right tub holds plastic beads and the left tub holds bath salts.

**Context2:** Stirred equally in water, the left tub holds plastic beads and the right tub holds bath salts.

**Target1:** The left tub turns smooth.

**Target2:** The right tub turns smooth.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `MS01f`, preserving every word while naming plastic beads first.

### MS01h (skill=`solubility_in_water` | sub=`soluble_solids_vanishing_in_water` | `bowl_table_salt_vs_dry_sand` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/5 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS01a` | parent=`MS01a`)

**Context1:** Table salt is stirred into a bowl of water by Maya.

**Context2:** Dry sand is stirred into a bowl of water by Maya.

**Target1:** The crystals vanish into clear water.

**Target2:** The grains remain visible below.

Review: 11w / 11w; 6w / 5w. Matched passive-voice twin of `MS01a` holding targets fixed.

### MS01i (skill=`solubility_in_water` | sub=`soluble_solids_vanishing_in_water` | `bottle_drink_mix_vs_chalk_dust` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS01b` | parent=`MS01b`)

**Context1:** After soccer, Leo shakes drink mix into a bottle of water.

**Context2:** After soccer, Leo shakes chalk dust into a bottle of water.

**Target1:** The powder blends completely away.

**Target2:** The specks drift around undissolved.

Review: 11w / 11w; 5w / 5w. Matched target-synonym twin of `MS01b` holding contexts fixed.

### MS02a (skill=`solubility_in_water` | sub=`dissolving_solids_and_solvent_matching` | `cup_hard_candy_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora swirls a piece of hard candy in a cup of water.

**Context2:** Nora swirls a piece of ceramic in a cup of water.

**Target1:** The piece shrinks steadily away.

**Target2:** The piece keeps full size.

Review: 12w / 11w; 5w / 5w. Household cup contrast between hard candy vs ceramic in water; parent for `MS02g`.

### MS02b (skill=`solubility_in_water` | sub=`dissolving_solids_and_solvent_matching` | `puddle_cotton_candy_vs_cotton_ball` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At a fair, Finn drops cotton candy into a puddle of water.

**Context2:** At a fair, Finn drops a cotton ball into a puddle of water.

**Target1:** The puff vanishes at once.

**Target2:** The wad holds together intact.

Review: 12w / 13w; 5w / 5w. Fairground puddle contrast between cotton candy vs cotton ball; zero context negation, parent for `MS02h`.

### MS02c (skill=`solubility_in_water` | sub=`dissolving_solids_and_solvent_matching` | `patio_rock_salt_vs_granite` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Rain splashes over a chunk of rock salt on a patio.

**Context2:** Rain splashes over a chunk of granite on a patio.

**Target1:** The chunk wears down into runoff.

**Target2:** The chunk sits unchanged outside.

Review: 11w / 10w; 6w / 5w. Patio rain contrast between rock salt vs granite.

### MS02d (skill=`solubility_in_water` | sub=`dissolving_solids_and_solvent_matching` | `sugar_water_vs_cooking_oil` | design=`solvent_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:4/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At a camp table, Clara stirs granulated sugar into a bowl of water.

**Context2:** At a camp table, Clara stirs granulated sugar into a bowl of cooking oil.

**Target1:** The sugar dissolves completely.

**Target2:** The sugar stays gritty below.

Review: 13w / 14w; 4w / 5w. Solvent contrast for granulated sugar in water vs cooking oil.

### MS02e (skill=`solubility_in_water` | sub=`dissolving_solids_and_solvent_matching` | `salt_water_vs_motor_oil` | design=`solvent_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A mechanic stirs table salt into a jar of water.

**Context2:** A mechanic stirs table salt into a jar of motor oil.

**Target1:** The grains disappear into solution.

**Target2:** The grains remain solid at bottom.

Review: 10w / 11w; 5w / 6w. Solvent contrast for table salt in water vs motor oil.

### MS02f (skill=`solubility_in_water` | sub=`dissolving_solids_and_solvent_matching` | `sugar_cube_water_vs_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stirred with a sugar cube, the left cup holds water and the right cup holds cooking oil.

**Context2:** Stirred with a sugar cube, the right cup holds water and the left cup holds cooking oil.

**Target1:** The left cube breaks down.

**Target2:** The right cube breaks down.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting sugar cube in water vs cooking oil; parent for converse `MS02i`.

### MS02g (skill=`solubility_in_water` | sub=`dissolving_solids_and_solvent_matching` | `cup_hard_candy_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS02a` | parent=`MS02a`)

**Context1:** Nora stirs a piece of hard candy in a cup of water.

**Context2:** Nora stirs a piece of ceramic in a cup of water.

**Target1:** The piece shrinks steadily away.

**Target2:** The piece keeps full size.

Review: 12w / 11w; 5w / 5w. Matched synonym-predicate twin of `MS02a` replacing `swirls` with `stirs`.

### MS02h (skill=`solubility_in_water` | sub=`dissolving_solids_and_solvent_matching` | `puddle_cotton_candy_vs_cotton_ball` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | control=`target_form` | target_form=`negated` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS02b` | parent=`MS02b`)

**Context1:** At a fair, Finn drops cotton candy into a puddle of water.

**Context2:** At a fair, Finn drops a cotton ball into a puddle of water.

**Target1:** The piece does not stay solid.

**Target2:** The piece does not dissolve away.

Review: 12w / 13w; 6w / 6w. Matched negated-target twin of `MS02b` with zero negation words in either context.

### MS02i (skill=`solubility_in_water` | sub=`dissolving_solids_and_solvent_matching` | `sugar_cube_water_vs_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS02f` | parent=`MS02f`)

**Context1:** Stirred with a sugar cube, the left cup holds water and the right cup holds cooking oil.

**Context2:** Stirred with a sugar cube, the right cup holds water and the left cup holds cooking oil.

**Target1:** The right cube lingers whole.

**Target2:** The left cube lingers whole.

Review: 17w / 17w; 5w / 5w. Matched converse-polarity twin of `MS02f` querying the undissolved cube.

### MS03a (skill=`solubility_in_water` | sub=`insoluble_grains_remaining_in_liquids` | `iced_tea_sugar_vs_coffee_grounds` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Toby stirs powdered sugar into a mug of iced tea.

**Context2:** Toby stirs coffee grounds into a mug of iced tea.

**Target1:** The drink clears smoothly.

**Target2:** The grit lingers inside.

Review: 10w / 10w; 4w / 4w. Household iced-tea contrast between powdered sugar vs coffee grounds; parent for `MS03g`.

### MS03b (skill=`solubility_in_water` | sub=`insoluble_grains_remaining_in_liquids` | `broth_salt_vs_cinnamon` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A cook stirs table salt into a pot of clear broth.

**Context2:** A cook stirs ground cinnamon into a pot of clear broth.

**Target1:** The broth turns uniform.

**Target2:** The specks drift visibly.

Review: 11w / 11w; 4w / 4w. Kitchen-prep broth contrast between table salt vs ground cinnamon; zero context negation, parent for `MS03h`.

### MS03c (skill=`solubility_in_water` | sub=`insoluble_grains_remaining_in_liquids` | `juice_brown_sugar_vs_wood_chips` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** By a camp stove, Ava stirs brown sugar into apple juice.

**Context2:** By a camp stove, Ava stirs wood chips into apple juice.

**Target1:** The scoop vanishes completely.

**Target2:** The chips remain whole.

Review: 11w / 11w; 4w / 4w. Camp-stove apple-juice contrast between brown sugar vs wood chips; parent for past-tense `MS03i`.

### MS03d (skill=`solubility_in_water` | sub=`insoluble_grains_remaining_in_liquids` | `vinegar_salt_vs_lentils` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At a food cart, Sam stirs table salt into vinegar.

**Context2:** At a food cart, Sam stirs dried lentils into vinegar.

**Target1:** The scoop dissolves away.

**Target2:** The pieces stay solid.

Review: 10w / 10w; 4w / 4w. Food-cart vinegar contrast between table salt vs dried lentils.

### MS03e (skill=`solubility_in_water` | sub=`insoluble_grains_remaining_in_liquids` | `water_instant_coffee_vs_dry_rice` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At a picnic bench, Dana shakes instant coffee into water.

**Context2:** At a picnic bench, Dana shakes dry rice into water.

**Target1:** The granules blend throughout.

**Target2:** The kernels sink unchanged.

Review: 10w / 10w; 4w / 4w. Picnic-bench water contrast between instant coffee vs dry rice.

### MS03f (skill=`solubility_in_water` | sub=`insoluble_grains_remaining_in_liquids` | `broth_salt_vs_dry_sand_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Swirled equally in clear broth, the left bowl holds table salt and the right bowl holds dry sand.

**Context2:** Swirled equally in clear broth, the right bowl holds table salt and the left bowl holds dry sand.

**Target1:** The left bowl loses all grit.

**Target2:** The right bowl loses all grit.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting table salt vs dry sand in clear broth; parent for converse `MS03j`.

### MS03g (skill=`solubility_in_water` | sub=`insoluble_grains_remaining_in_liquids` | `iced_tea_sugar_vs_coffee_grounds` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS03a` | parent=`MS03a`)

**Context1:** Toby mixes powdered sugar into a mug of iced tea.

**Context2:** Toby mixes coffee grounds into a mug of iced tea.

**Target1:** The drink clears smoothly.

**Target2:** The grit lingers inside.

Review: 10w / 10w; 4w / 4w. Matched synonym-predicate twin of `MS03a` replacing `stirs` with `mixes`.

### MS03h (skill=`solubility_in_water` | sub=`insoluble_grains_remaining_in_liquids` | `broth_salt_vs_cinnamon` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS03b` | parent=`MS03b`)

**Context1:** A cook stirs table salt into a pot of clear broth.

**Context2:** A cook stirs ground cinnamon into a pot of clear broth.

**Target1:** The specks do not drift around.

**Target2:** The specks do not dissolve away.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `MS03b` with zero negation words in either context.

### MS03i (skill=`solubility_in_water` | sub=`insoluble_grains_remaining_in_liquids` | `juice_brown_sugar_vs_wood_chips` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS03c` | parent=`MS03c`)

**Context1:** By a camp stove, Ava stirred brown sugar into apple juice.

**Context2:** By a camp stove, Ava stirred wood chips into apple juice.

**Target1:** The scoop vanished completely.

**Target2:** The chips remained whole.

Review: 11w / 11w; 4w / 4w. Matched past-tense twin of `MS03c`.

### MS03j (skill=`solubility_in_water` | sub=`insoluble_grains_remaining_in_liquids` | `broth_salt_vs_dry_sand_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS03f` | parent=`MS03f`)

**Context1:** Swirled equally in clear broth, the left bowl holds table salt and the right bowl holds dry sand.

**Context2:** Swirled equally in clear broth, the right bowl holds table salt and the left bowl holds dry sand.

**Target1:** The right bowl keeps solid grit.

**Target2:** The left bowl keeps solid grit.

Review: 18w / 18w; 6w / 6w. Matched converse-polarity twin of `MS03f` querying the gritty bowl.

### MS04a (skill=`solubility_in_water` | sub=`reverse_solubility_diagnosis` | `water_instant_coffee_vs_grounds_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:8/9, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stirred in water, the brown grains disappear completely.

**Context2:** Stirred in water, the brown grains stay gritty inside.

**Target1:** The scoop held instant coffee.

**Target2:** The scoop held coffee grounds.

Review: 8w / 9w; 5w / 5w. Reverse substance diagnosis contrasting instant coffee vs coffee grounds; parent for `MS04h`.

### MS04b (skill=`solubility_in_water` | sub=`reverse_solubility_diagnosis` | `rain_rock_salt_vs_gravel_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:6/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Washed by rain, the rough chunks slowly shrink away.

**Context2:** Washed by rain, the rough chunks keep full size.

**Target1:** The pile consists of rock salt.

**Target2:** The pile consists of gravel.

Review: 9w / 9w; 6w / 5w. Reverse substance diagnosis contrasting rock salt vs gravel; parent for past-tense `MS04i`.

### MS04c (skill=`solubility_in_water` | sub=`reverse_solubility_diagnosis` | `bowl_bath_salts_vs_beads_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/10, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Swirled in warm water, the colored pieces vanish completely.

**Context2:** Swirled in warm water, the colored pieces stay solid inside.

**Target1:** The bowl received bath salts.

**Target2:** The bowl received plastic beads.

Review: 9w / 10w; 5w / 5w. Reverse substance diagnosis contrasting bath salts vs plastic beads.

### MS04d (skill=`solubility_in_water` | sub=`reverse_solubility_diagnosis` | `block_soluble_vs_insoluble_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/10, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Swirled inside water, the small block shrinks until smooth.

**Context2:** Swirled inside water, the small block keeps every crisp edge.

**Target1:** The solid is soluble.

**Target2:** The solid is insoluble.

Review: 9w / 10w; 4w / 4w. Reverse solubility-property diagnosis from shrinking vs intact edges.

### MS04e (skill=`solubility_in_water` | sub=`reverse_solubility_diagnosis` | `salt_solvent_water_vs_oil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/10, T:4/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stirred with table salt, the clear liquid turns smooth.

**Context2:** Stirred with table salt, the clear liquid keeps gritty crystals.

**Target1:** The bottle stores water.

**Target2:** The bottle stores cooking oil.

Review: 9w / 10w; 4w / 5w. Reverse solvent diagnosis from dissolving vs gritty table salt.

### MS04f (skill=`solubility_in_water` | sub=`reverse_solubility_diagnosis` | `scoops_brown_sugar_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stirred equally in water, the left scoop vanishes and the right scoop stays gritty.

**Context2:** Stirred equally in water, the right scoop vanishes and the left scoop stays gritty.

**Target1:** The left scoop carried brown sugar.

**Target2:** The right scoop carried brown sugar.

Review: 14w / 14w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which scoop held brown sugar; parent for `MS04g`.

### MS04g (skill=`solubility_in_water` | sub=`reverse_solubility_diagnosis` | `scoops_brown_sugar_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS04f` | parent=`MS04f`)

**Context1:** Stirred equally in water, the right scoop stays gritty and the left scoop vanishes.

**Context2:** Stirred equally in water, the left scoop stays gritty and the right scoop vanishes.

**Target1:** The left scoop carried brown sugar.

**Target2:** The right scoop carried brown sugar.

Review: 14w / 14w; 6w / 6w. Strict mention-order twin of `MS04f`, preserving every word while naming the gritty scoop first.

### MS04h (skill=`solubility_in_water` | sub=`reverse_solubility_diagnosis` | `water_instant_coffee_vs_grounds_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:8/9, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS04a` | parent=`MS04a`)

**Context1:** Stirred in water, the brown grains disappear completely.

**Context2:** Stirred in water, the brown grains stay gritty inside.

**Target1:** The scoop contained instant coffee.

**Target2:** The scoop contained coffee grounds.

Review: 8w / 9w; 5w / 5w. Matched target-synonym twin of `MS04a` holding contexts fixed.

### MS04i (skill=`solubility_in_water` | sub=`reverse_solubility_diagnosis` | `rain_rock_salt_vs_gravel_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:9/9, T:6/5 | control=`tense` | tense=`past` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS04b` | parent=`MS04b`)

**Context1:** Washed by rain, the rough chunks slowly shrank away.

**Context2:** Washed by rain, the rough chunks kept full size.

**Target1:** The pile consisted of rock salt.

**Target2:** The pile consisted of gravel.

Review: 9w / 9w; 6w / 5w. Matched past-tense twin of `MS04b`.

### MS05a (skill=`dissolution_rate_factors` | sub=`stirring_vs_standing_still` | `mug_sugar_stir_vs_aside` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:4/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Elena stirs a mug of water holding granulated sugar.

**Context2:** Elena sets a mug of water holding granulated sugar aside.

**Target1:** The sugar dissolves quickly.

**Target2:** The sugar sits at bottom.

Review: 9w / 10w; 4w / 5w. Household mug contrast between stirring vs setting aside; parent for passive `MS05h`.

### MS05b (skill=`dissolution_rate_factors` | sub=`stirring_vs_standing_still` | `bottle_drink_mix_shake_vs_rest` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** By the bench, Liam shakes a bottle of water with drink mix.

**Context2:** By the bench, Liam rests a bottle of water with drink mix.

**Target1:** The powder blends away fast.

**Target2:** The powder settles at bottom.

Review: 12w / 12w; 5w / 5w. Sports bottle contrast between shaking vs resting still; parent for `MS05i`.

### MS05c (skill=`dissolution_rate_factors` | sub=`stirring_vs_standing_still` | `cup_instant_coffee_swirl_vs_untouched` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Nadia swirls a cup of water with instant coffee.

**Context2:** At camp, Nadia leaves a cup of water with instant coffee untouched.

**Target1:** The granules vanish within seconds.

**Target2:** The granules linger for minutes.

Review: 11w / 12w; 5w / 5w. Camp cup contrast between swirling vs leaving untouched.

### MS05d (skill=`dissolution_rate_factors` | sub=`stirring_vs_standing_still` | `pail_baking_soda_stir_vs_still` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:4/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In a pail of water, a cleaner stirs baking soda briskly.

**Context2:** In a pail of water, a cleaner lets baking soda sit still.

**Target1:** The powder disappears rapidly.

**Target2:** The powder stays piled below.

Review: 11w / 12w; 4w / 5w. Utility pail contrast between stirring briskly vs letting sit still.

### MS05e (skill=`dissolution_rate_factors` | sub=`stirring_vs_standing_still` | `jug_brown_sugar_whisk_vs_untouched` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At a stand, Hugo whisks brown sugar inside a jug of iced tea.

**Context2:** At a stand, Hugo leaves brown sugar untouched inside a jug of iced tea.

**Target1:** The sugar spreads evenly fast.

**Target2:** The sugar remains clumped below.

Review: 13w / 14w; 5w / 5w. Street-stand jug contrast between whisking vs leaving untouched.

### MS05f (skill=`dissolution_rate_factors` | sub=`stirring_vs_standing_still` | `tubs_bath_salts_swirl_vs_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** With bath salts in water, the left tub is swirled and the right tub sits still.

**Context2:** With bath salts in water, the right tub is swirled and the left tub sits still.

**Target1:** The left salts break down first.

**Target2:** The right salts break down first.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting swirled vs still bath salts; parent for `MS05g`.

### MS05g (skill=`dissolution_rate_factors` | sub=`stirring_vs_standing_still` | `tubs_bath_salts_swirl_vs_still_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS05f` | parent=`MS05f`)

**Context1:** With bath salts in water, the right tub sits still and the left tub is swirled.

**Context2:** With bath salts in water, the left tub sits still and the right tub is swirled.

**Target1:** The left salts break down first.

**Target2:** The right salts break down first.

Review: 16w / 16w; 6w / 6w. Strict mention-order twin of `MS05f`, preserving every word while naming the still tub first.

### MS05h (skill=`dissolution_rate_factors` | sub=`stirring_vs_standing_still` | `mug_sugar_stir_vs_aside` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:4/5 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS05a` | parent=`MS05a`)

**Context1:** A mug of water holding granulated sugar is stirred by Elena.

**Context2:** A mug of water holding granulated sugar is set aside by Elena.

**Target1:** The sugar dissolves quickly.

**Target2:** The sugar sits at bottom.

Review: 11w / 12w; 4w / 5w. Matched passive-voice twin of `MS05a` holding targets fixed.

### MS05i (skill=`dissolution_rate_factors` | sub=`stirring_vs_standing_still` | `bottle_drink_mix_shake_vs_rest` | design=`action_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS05b` | parent=`MS05b`)

**Context1:** By the bench, Liam shakes a bottle of water with drink mix.

**Context2:** By the bench, Liam rests a bottle of water with drink mix.

**Target1:** The powder mixes evenly fast.

**Target2:** The powder pools at bottom.

Review: 12w / 12w; 5w / 5w. Matched target-synonym twin of `MS05b` holding contexts fixed.

### MS06a (skill=`dissolution_rate_factors` | sub=`hot_vs_cold_water_dissolving` | `mug_sugar_cube_hot_vs_cold` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Iris drops a sugar cube into a mug of hot water.

**Context2:** Iris drops a sugar cube into a mug of cold water.

**Target1:** The cube breaks apart rapidly.

**Target2:** The cube holds shape at first.

Review: 11w / 11w; 5w / 6w. Household mug contrast between hot vs cold water on a sugar cube; parent for `MS06g`.

### MS06b (skill=`dissolution_rate_factors` | sub=`hot_vs_cold_water_dissolving` | `cup_instant_coffee_warm_vs_icy` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Jude stirs instant coffee into warm water.

**Context2:** At camp, Jude stirs instant coffee into icy water.

**Target1:** The granules dissolve right away.

**Target2:** The granules linger for minutes.

Review: 9w / 9w; 5w / 5w. Camp cup contrast between warm vs icy water on instant coffee; zero context negation, parent for `MS06h`.

### MS06c (skill=`dissolution_rate_factors` | sub=`hot_vs_cold_water_dissolving` | `candy_warm_vs_cold_water` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** After practice, Kate swirls a hard candy in warm water.

**Context2:** After practice, Kate swirls a hard candy in cold water.

**Target1:** The candy shrinks noticeably fast.

**Target2:** The candy stays bulky for minutes.

Review: 10w / 10w; 5w / 6w. Hard-candy contrast in warm vs cold water.

### MS06d (skill=`dissolution_rate_factors` | sub=`hot_vs_cold_water_dissolving` | `bowl_brown_sugar_hot_vs_cold` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A baker stirs brown sugar into a bowl of hot water.

**Context2:** A baker stirs brown sugar into a bowl of cold water.

**Target1:** The sugar vanishes quickly.

**Target2:** The sugar remains gritty at first.

Review: 11w / 11w; 4w / 6w. Bakery bowl contrast between hot vs cold water on brown sugar.

### MS06e (skill=`dissolution_rate_factors` | sub=`hot_vs_cold_water_dissolving` | `bucket_rock_salt_hot_vs_cold` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In a wash bucket, a crew stirs rock salt into hot water.

**Context2:** In a wash bucket, a crew stirs rock salt into cold water.

**Target1:** The crystals disappear briskly.

**Target2:** The crystals sit intact at first.

Review: 12w / 12w; 4w / 6w. Street-crew bucket contrast between hot vs cold water on rock salt.

### MS06f (skill=`dissolution_rate_factors` | sub=`hot_vs_cold_water_dissolving` | `cups_table_salt_hot_vs_cold_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stirred equally with table salt, the left cup holds hot water and the right cup holds cold water.

**Context2:** Stirred equally with table salt, the right cup holds hot water and the left cup holds cold water.

**Target1:** The left salt finishes first.

**Target2:** The right salt finishes first.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting hot vs cold water with table salt; parent for converse `MS06i`.

### MS06g (skill=`dissolution_rate_factors` | sub=`hot_vs_cold_water_dissolving` | `mug_sugar_cube_hot_vs_cold` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS06a` | parent=`MS06a`)

**Context1:** Iris places a sugar cube into a mug of hot water.

**Context2:** Iris places a sugar cube into a mug of cold water.

**Target1:** The cube breaks apart rapidly.

**Target2:** The cube holds shape at first.

Review: 11w / 11w; 5w / 6w. Matched synonym-predicate twin of `MS06a` replacing `drops` with `places`.

### MS06h (skill=`dissolution_rate_factors` | sub=`hot_vs_cold_water_dissolving` | `cup_instant_coffee_warm_vs_icy` | design=`temperature_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS06b` | parent=`MS06b`)

**Context1:** At camp, Jude stirs instant coffee into warm water.

**Context2:** At camp, Jude stirs instant coffee into icy water.

**Target1:** The granules do not linger long.

**Target2:** The granules do not dissolve fast.

Review: 9w / 9w; 6w / 6w. Matched negated-target twin of `MS06b` with zero negation words in either context.

### MS06i (skill=`dissolution_rate_factors` | sub=`hot_vs_cold_water_dissolving` | `cups_table_salt_hot_vs_cold_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS06f` | parent=`MS06f`)

**Context1:** Stirred equally with table salt, the left cup holds hot water and the right cup holds cold water.

**Context2:** Stirred equally with table salt, the right cup holds hot water and the left cup holds cold water.

**Target1:** The right salt lags behind.

**Target2:** The left salt lags behind.

Review: 18w / 18w; 5w / 5w. Matched converse-polarity twin of `MS06f` querying the slower cup.

### MS07a (skill=`dissolution_rate_factors` | sub=`fine_powder_vs_large_chunks` | `bowl_powdered_sugar_vs_cube` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:5/4 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Luis stirs powdered sugar into a bowl of water.

**Context2:** Luis stirs a sugar cube into a bowl of water.

**Target1:** The sugar vanishes right away.

**Target2:** The cube shrinks slowly.

Review: 9w / 10w; 5w / 4w. Household bowl contrast between powdered sugar vs sugar cube; parent for `MS07g`.

### MS07b (skill=`dissolution_rate_factors` | sub=`fine_powder_vs_large_chunks` | `pail_fine_salt_vs_rock_salt` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A worker stirs fine table salt into a pail of water.

**Context2:** A worker stirs coarse rock salt into a pail of water.

**Target1:** The fine grains dissolve quickly.

**Target2:** The coarse chunks linger below.

Review: 11w / 11w; 5w / 5w. Utility pail contrast between fine table salt vs coarse rock salt; zero context negation, parent for `MS07h`.

### MS07c (skill=`dissolution_rate_factors` | sub=`fine_powder_vs_large_chunks` | `cup_crushed_vs_whole_candy` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At a stand, Mia drops crushed hard candy into a cup of water.

**Context2:** At a stand, Mia drops whole hard candy into a cup of water.

**Target1:** The crumbs disappear rapidly.

**Target2:** The lump stays solid for minutes.

Review: 13w / 13w; 4w / 6w. Stand cup contrast between crushed vs whole hard candy; parent for past-tense `MS07i`.

### MS07d (skill=`dissolution_rate_factors` | sub=`fine_powder_vs_large_chunks` | `mug_granulated_sugar_vs_cube` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** By a stream, Noah swirls granulated sugar inside a mug of water.

**Context2:** By a stream, Noah swirls a sugar cube inside a mug of water.

**Target1:** The loose grains blend quickly.

**Target2:** The packed block holds firm.

Review: 12w / 13w; 5w / 5w. Streamside mug contrast between granulated sugar vs sugar cube.

### MS07e (skill=`dissolution_rate_factors` | sub=`fine_powder_vs_large_chunks` | `pavement_table_salt_vs_rock_salt` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:5/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** On wet pavement, a crew spreads fine table salt.

**Context2:** On wet pavement, a crew spreads large rock salt.

**Target1:** The powder breaks down fast.

**Target2:** The chunks remain visible at first.

Review: 9w / 9w; 5w / 6w. Wet-pavement contrast between fine table salt vs large rock salt.

### MS07f (skill=`dissolution_rate_factors` | sub=`fine_powder_vs_large_chunks` | `jars_table_salt_vs_rock_salt_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stirred equally in water, the left jar holds table salt and the right jar holds rock salt.

**Context2:** Stirred equally in water, the right jar holds table salt and the left jar holds rock salt.

**Target1:** The left salt finishes first.

**Target2:** The right salt finishes first.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting table salt vs rock salt; parent for converse `MS07j`.

### MS07g (skill=`dissolution_rate_factors` | sub=`fine_powder_vs_large_chunks` | `bowl_powdered_sugar_vs_cube` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/10, T:5/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS07a` | parent=`MS07a`)

**Context1:** Luis swirls powdered sugar into a bowl of water.

**Context2:** Luis swirls a sugar cube into a bowl of water.

**Target1:** The sugar vanishes right away.

**Target2:** The cube shrinks slowly.

Review: 9w / 10w; 5w / 4w. Matched synonym-predicate twin of `MS07a` replacing `stirs` with `swirls`.

### MS07h (skill=`dissolution_rate_factors` | sub=`fine_powder_vs_large_chunks` | `pail_fine_salt_vs_rock_salt` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS07b` | parent=`MS07b`)

**Context1:** A worker stirs fine table salt into a pail of water.

**Context2:** A worker stirs coarse rock salt into a pail of water.

**Target1:** The salt does not linger long.

**Target2:** The salt does not dissolve fast.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `MS07b` with zero negation words in either context.

### MS07i (skill=`dissolution_rate_factors` | sub=`fine_powder_vs_large_chunks` | `cup_crushed_vs_whole_candy` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/6 | control=`tense` | tense=`past` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS07c` | parent=`MS07c`)

**Context1:** At a stand, Mia dropped crushed hard candy into a cup of water.

**Context2:** At a stand, Mia dropped whole hard candy into a cup of water.

**Target1:** The crumbs disappeared rapidly.

**Target2:** The lump stayed solid for minutes.

Review: 13w / 13w; 4w / 6w. Matched past-tense twin of `MS07c`.

### MS07j (skill=`dissolution_rate_factors` | sub=`fine_powder_vs_large_chunks` | `jars_table_salt_vs_rock_salt_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS07f` | parent=`MS07f`)

**Context1:** Stirred equally in water, the left jar holds table salt and the right jar holds rock salt.

**Context2:** Stirred equally in water, the right jar holds table salt and the left jar holds rock salt.

**Target1:** The right salt takes longer.

**Target2:** The left salt takes longer.

Review: 17w / 17w; 5w / 5w. Matched converse-polarity twin of `MS07f` querying the slower salt.

### MS08a (skill=`dissolution_rate_factors` | sub=`reverse_dissolution_rate_diagnosis` | `mug_sugar_cube_temp_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/14, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Dropped into a mug of water, the sugar cube dissolves within seconds.

**Context2:** Dropped into a mug of water, the sugar cube sits mostly whole for minutes.

**Target1:** The mug holds hot water.

**Target2:** The mug holds cold water.

Review: 12w / 14w; 5w / 5w. Reverse water-temperature diagnosis from sugar-cube dissolving speed; parent for `MS08h`.

### MS08b (skill=`dissolution_rate_factors` | sub=`reverse_dissolution_rate_diagnosis` | `jar_table_vs_rock_salt_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stirred into cool water, the salt in the jar vanishes almost at once.

**Context2:** Stirred into cool water, the salt in the jar stays chunky for minutes.

**Target1:** The jar carries table salt.

**Target2:** The jar carries rock salt.

Review: 13w / 13w; 5w / 5w. Reverse grain-size substance diagnosis from salt dissolving speed; parent for past-tense `MS08i`.

### MS08c (skill=`dissolution_rate_factors` | sub=`reverse_dissolution_rate_diagnosis` | `bottle_drink_mix_agitation_reverse` | design=`outcome_swap__action_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/14, T:4/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Inside a bottle of water, the drink mix dissolves evenly within seconds.

**Context2:** Inside a bottle of water, the drink mix sits piled at bottom for minutes.

**Target1:** Someone shook the bottle.

**Target2:** Someone left the bottle still.

Review: 12w / 14w; 4w / 5w. Reverse agitation diagnosis from drink-mix dissolving vs settling.

### MS08d (skill=`dissolution_rate_factors` | sub=`reverse_dissolution_rate_diagnosis` | `camp_cup_coffee_temp_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Inside a camp cup of water, the instant coffee vanishes right away.

**Context2:** Inside a camp cup of water, the instant coffee stays grainy for minutes.

**Target1:** The cup stores warm water.

**Target2:** The cup stores cold water.

Review: 12w / 13w; 5w / 5w. Reverse water-temperature diagnosis from instant-coffee dissolving speed.

### MS08e (skill=`dissolution_rate_factors` | sub=`reverse_dissolution_rate_diagnosis` | `scoop_powder_vs_chunks_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Stirred equally in cool water, the soluble scoop vanishes right away.

**Context2:** Stirred equally in cool water, the soluble scoop shrinks very slowly.

**Target1:** The scoop came as fine powder.

**Target2:** The scoop came as solid chunks.

Review: 11w / 11w; 6w / 6w. Reverse particle-size diagnosis from dissolving speed of an anonymous soluble solid.

### MS08f (skill=`dissolution_rate_factors` | sub=`reverse_dissolution_rate_diagnosis` | `cups_brown_sugar_hot_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** With brown sugar in two cups, the left dissolves fast and the right stays grainy.

**Context2:** With brown sugar in two cups, the right dissolves fast and the left stays grainy.

**Target1:** The left cup keeps hot water.

**Target2:** The right cup keeps hot water.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which cup holds hot water; parent for `MS08g`.

### MS08g (skill=`dissolution_rate_factors` | sub=`reverse_dissolution_rate_diagnosis` | `cups_brown_sugar_hot_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS08f` | parent=`MS08f`)

**Context1:** With brown sugar in two cups, the right stays grainy and the left dissolves fast.

**Context2:** With brown sugar in two cups, the left stays grainy and the right dissolves fast.

**Target1:** The left cup keeps hot water.

**Target2:** The right cup keeps hot water.

Review: 15w / 15w; 6w / 6w. Strict mention-order twin of `MS08f`, preserving every word while naming the slow cup first.

### MS08h (skill=`dissolution_rate_factors` | sub=`reverse_dissolution_rate_diagnosis` | `mug_sugar_cube_temp_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/14, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS08a` | parent=`MS08a`)

**Context1:** Dropped into a mug of water, the sugar cube dissolves within seconds.

**Context2:** Dropped into a mug of water, the sugar cube sits mostly whole for minutes.

**Target1:** The mug contains steaming water.

**Target2:** The mug contains chilled water.

Review: 12w / 14w; 5w / 5w. Matched target-synonym twin of `MS08a` holding contexts fixed.

### MS08i (skill=`dissolution_rate_factors` | sub=`reverse_dissolution_rate_diagnosis` | `jar_table_vs_rock_salt_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS08b` | parent=`MS08b`)

**Context1:** Stirred into cool water, the salt in the jar vanished almost at once.

**Context2:** Stirred into cool water, the salt in the jar stayed chunky for minutes.

**Target1:** The jar carried table salt.

**Target2:** The jar carried rock salt.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `MS08b`.

### MS09a (skill=`liquid_miscibility_and_suspension_settling` | sub=`miscible_liquids_blending_uniformly` | `bowl_vinegar_vs_olive_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/9, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Vera stirs vinegar into a bowl of water.

**Context2:** Vera stirs olive oil into a bowl of water.

**Target1:** The liquids blend into one layer.

**Target2:** The liquids split into two layers.

Review: 8w / 9w; 6w / 6w. Household bowl contrast between vinegar vs olive oil in water; parent for passive `MS09h`.

### MS09b (skill=`liquid_miscibility_and_suspension_settling` | sub=`miscible_liquids_blending_uniformly` | `jar_alcohol_vs_paint_thinner` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A painter stirs rubbing alcohol into a jar of water.

**Context2:** A painter stirs paint thinner into a jar of water.

**Target1:** The liquids merge evenly together.

**Target2:** The liquids pull apart inside.

Review: 10w / 10w; 5w / 5w. Workshop jar contrast between rubbing alcohol vs paint thinner; parent for `MS09i`.

### MS09c (skill=`liquid_miscibility_and_suspension_settling` | sub=`miscible_liquids_blending_uniformly` | `cup_apple_juice_vs_peanut_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At camp, Ravi swirls apple juice into a cup of water.

**Context2:** At camp, Ravi swirls peanut oil into a cup of water.

**Target1:** The mixture turns smooth throughout.

**Target2:** The mixture beads into droplets.

Review: 11w / 11w; 5w / 5w. Camp cup contrast between apple juice vs peanut oil.

### MS09d (skill=`liquid_miscibility_and_suspension_settling` | sub=`miscible_liquids_blending_uniformly` | `tea_cranberry_vs_sesame_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At a food cart, Sara whisks cranberry juice into iced tea.

**Context2:** At a food cart, Sara whisks sesame oil into iced tea.

**Target1:** The drink mixes completely smooth.

**Target2:** The drink streaks with slick pools.

Review: 11w / 11w; 5w / 6w. Street-cart contrast between cranberry juice vs sesame oil in iced tea.

### MS09e (skill=`liquid_miscibility_and_suspension_settling` | sub=`miscible_liquids_blending_uniformly` | `coffee_milk_vs_melted_butter` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** By a bench, Theo pours milk into a mug of black coffee.

**Context2:** By a bench, Theo pours melted butter into a mug of black coffee.

**Target1:** The liquids unite evenly inside.

**Target2:** The liquids part sharply inside.

Review: 12w / 13w; 5w / 5w. Bench mug contrast between milk vs melted butter in black coffee.

### MS09f (skill=`liquid_miscibility_and_suspension_settling` | sub=`miscible_liquids_blending_uniformly` | `cups_vinegar_vs_baby_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Stirred equally with water, the left cup gets vinegar and the right cup gets baby oil.

**Context2:** Stirred equally with water, the right cup gets vinegar and the left cup gets baby oil.

**Target1:** The left cup stays uniform.

**Target2:** The right cup stays uniform.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting vinegar vs baby oil; parent for `MS09g`.

### MS09g (skill=`liquid_miscibility_and_suspension_settling` | sub=`miscible_liquids_blending_uniformly` | `cups_vinegar_vs_baby_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`MS09f` | parent=`MS09f`)

**Context1:** Stirred equally with water, the right cup gets baby oil and the left cup gets vinegar.

**Context2:** Stirred equally with water, the left cup gets baby oil and the right cup gets vinegar.

**Target1:** The left cup stays uniform.

**Target2:** The right cup stays uniform.

Review: 16w / 16w; 5w / 5w. Strict mention-order twin of `MS09f`, preserving every word while naming baby oil first.

### MS09h (skill=`liquid_miscibility_and_suspension_settling` | sub=`miscible_liquids_blending_uniformly` | `bowl_vinegar_vs_olive_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`MS09a` | parent=`MS09a`)

**Context1:** Vinegar is stirred into a bowl of water by Vera.

**Context2:** Olive oil is stirred into a bowl of water by Vera.

**Target1:** The liquids blend into one layer.

**Target2:** The liquids split into two layers.

Review: 10w / 11w; 6w / 6w. Matched passive-voice twin of `MS09a` holding targets fixed.

### MS09i (skill=`liquid_miscibility_and_suspension_settling` | sub=`miscible_liquids_blending_uniformly` | `jar_alcohol_vs_paint_thinner` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`MS09b` | parent=`MS09b`)

**Context1:** A painter stirs rubbing alcohol into a jar of water.

**Context2:** A painter stirs paint thinner into a jar of water.

**Target1:** The liquids combine into one.

**Target2:** The liquids divide into two.

Review: 10w / 10w; 5w / 5w. Matched target-synonym twin of `MS09b` holding contexts fixed.

### MS10a (skill=`liquid_miscibility_and_suspension_settling` | sub=`shaken_oil_and_water_reseparating` | `jar_juice_vs_sesame_oil_rest` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Owen shakes apple juice with water in a jar, then lets it sit.

**Context2:** Owen shakes sesame oil with water in a jar, then lets it sit.

**Target1:** The mixture stays evenly blended.

**Target2:** The mixture breaks back apart.

Review: 13w / 13w; 5w / 5w. Household jar contrast between shaken apple juice vs sesame oil after resting; parent for `MS10g`.

### MS10b (skill=`liquid_miscibility_and_suspension_settling` | sub=`shaken_oil_and_water_reseparating` | `bottle_alcohol_vs_motor_oil_rest` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A mechanic shakes rubbing alcohol with water in a bottle, then waits.

**Context2:** A mechanic shakes motor oil with water in a bottle, then waits.

**Target1:** The contents hold together smoothly.

**Target2:** The contents separate into bands.

Review: 12w / 12w; 5w / 5w. Garage bottle contrast between rubbing alcohol vs motor oil; zero context negation, parent for `MS10h`.

### MS10c (skill=`liquid_miscibility_and_suspension_settling` | sub=`shaken_oil_and_water_reseparating` | `broth_vinegar_vs_olive_oil_rest` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** In a diner bottle, Zoe shakes vinegar with clear broth, then rests it.

**Context2:** In a diner bottle, Zoe shakes olive oil with clear broth, then rests it.

**Target1:** The blend remains uniform throughout.

**Target2:** The blend divides into layers.

Review: 13w / 14w; 5w / 5w. Diner-bottle contrast between vinegar vs olive oil with clear broth.

### MS10d (skill=`liquid_miscibility_and_suspension_settling` | sub=`shaken_oil_and_water_reseparating` | `flask_cranberry_vs_peanut_oil_rest` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At camp, Rosa shakes cranberry juice with water in a flask, then pauses.

**Context2:** At camp, Rosa shakes peanut oil with water in a flask, then pauses.

**Target1:** The flask keeps one steady phase.

**Target2:** The flask forms two sharp bands.

Review: 13w / 13w; 6w / 6w. Camp-flask contrast between cranberry juice vs peanut oil.

### MS10e (skill=`liquid_miscibility_and_suspension_settling` | sub=`shaken_oil_and_water_reseparating` | `cooler_orange_vs_mineral_oil_rest` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** By a cooler, Kyle shakes orange juice with water, then sets it still.

**Context2:** By a cooler, Kyle shakes mineral oil with water, then sets it still.

**Target1:** The liquid continues evenly mixed.

**Target2:** The liquid splits into sections.

Review: 13w / 13w; 5w / 5w. Sideline contrast between orange juice vs mineral oil.

### MS10f (skill=`liquid_miscibility_and_suspension_settling` | sub=`shaken_oil_and_water_reseparating` | `bottles_vinegar_vs_cooking_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Shaken equally with water then rested, the left bottle holds vinegar and the right holds cooking oil.

**Context2:** Shaken equally with water then rested, the right bottle holds vinegar and the left holds cooking oil.

**Target1:** The right bottle parts into layers.

**Target2:** The left bottle parts into layers.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting vinegar vs cooking oil; parent for converse `MS10i`.

### MS10g (skill=`liquid_miscibility_and_suspension_settling` | sub=`shaken_oil_and_water_reseparating` | `jar_juice_vs_sesame_oil_rest` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`MS10a` | parent=`MS10a`)

**Context1:** Owen mixes apple juice with water in a jar, then lets it sit.

**Context2:** Owen mixes sesame oil with water in a jar, then lets it sit.

**Target1:** The mixture stays evenly blended.

**Target2:** The mixture breaks back apart.

Review: 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `MS10a` replacing `shakes` with `mixes`.

### MS10h (skill=`liquid_miscibility_and_suspension_settling` | sub=`shaken_oil_and_water_reseparating` | `bottle_alcohol_vs_motor_oil_rest` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`MS10b` | parent=`MS10b`)

**Context1:** A mechanic shakes rubbing alcohol with water in a bottle, then waits.

**Context2:** A mechanic shakes motor oil with water in a bottle, then waits.

**Target1:** The contents do not separate apart.

**Target2:** The contents do not stay blended.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `MS10b` with zero negation words in either context.

### MS10i (skill=`liquid_miscibility_and_suspension_settling` | sub=`shaken_oil_and_water_reseparating` | `bottles_vinegar_vs_cooking_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`MS10f` | parent=`MS10f`)

**Context1:** Shaken equally with water then rested, the left bottle holds vinegar and the right holds cooking oil.

**Context2:** Shaken equally with water then rested, the right bottle holds vinegar and the left holds cooking oil.

**Target1:** The left bottle stays smoothly mixed.

**Target2:** The right bottle stays smoothly mixed.

Review: 17w / 17w; 6w / 6w. Matched converse-polarity twin of `MS10f` querying the miscible bottle.

### MS11a (skill=`liquid_miscibility_and_suspension_settling` | sub=`suspensions_settling_vs_true_solutions` | `jar_muddy_water_vs_iced_tea_settle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mila leaves a jar of stirred muddy water untouched for hours.

**Context2:** Mila leaves a jar of stirred iced tea untouched for hours.

**Target1:** The jar settles with sediment below.

**Target2:** The jar stays uniform throughout.

Review: 11w / 11w; 6w / 5w. Camp-jar settling contrast between muddy water vs iced tea; parent for `MS11g`.

### MS11b (skill=`liquid_miscibility_and_suspension_settling` | sub=`suspensions_settling_vs_true_solutions` | `cup_coffee_grounds_vs_instant_settle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Gavin stirs a pinch of coffee grounds in a cup of water, then lets it rest.

**Context2:** Gavin stirs a pinch of instant coffee in a cup of water, then lets it rest.

**Target1:** The cup collects grit at bottom.

**Target2:** The cup holds even color throughout.

Review: 16w / 16w; 6w / 6w. Household cup contrast between coffee grounds vs instant coffee; zero context negation, parent for `MS11h`.

### MS11c (skill=`liquid_miscibility_and_suspension_settling` | sub=`suspensions_settling_vs_true_solutions` | `bowl_chalk_dust_vs_table_salt_settle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** After stirring a pinch of chalk dust in a bowl of water, Tessa waits overnight.

**Context2:** After stirring a pinch of table salt in a bowl of water, Tessa waits overnight.

**Target1:** The bowl drops pale powder below.

**Target2:** The bowl remains clear throughout.

Review: 15w / 15w; 6w / 5w. Overnight bowl contrast between chalk dust vs table salt; parent for past-tense `MS11i`.

### MS11d (skill=`liquid_miscibility_and_suspension_settling` | sub=`suspensions_settling_vs_true_solutions` | `pail_dry_sand_vs_rock_salt_settle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In a pail of water, a crew stirs a pinch of dry sand, then pauses.

**Context2:** In a pail of water, a crew stirs a pinch of rock salt, then pauses.

**Target1:** The pail gathers grit at bottom.

**Target2:** The pail keeps clear water throughout.

Review: 15w / 15w; 6w / 6w. Utility-pail contrast between dry sand vs rock salt.

### MS11e (skill=`liquid_miscibility_and_suspension_settling` | sub=`suspensions_settling_vs_true_solutions` | `jar_cornmeal_vs_sugar_settle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:8/8 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Diego stirs a spoonful of cornmeal into a jar of water and sets it still.

**Context2:** Diego stirs a spoonful of granulated sugar into a jar of water and sets it still.

**Target1:** The mixture clears on top with grit below.

**Target2:** The mixture continues even from top to bottom.

Review: 15w / 16w; 8w / 8w. Workshop-jar contrast between cornmeal vs granulated sugar.

### MS11f (skill=`liquid_miscibility_and_suspension_settling` | sub=`suspensions_settling_vs_true_solutions` | `cups_cornmeal_vs_drink_mix_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stirred lightly in water then rested, the left cup holds cornmeal and the right cup holds drink mix.

**Context2:** Stirred lightly in water then rested, the right cup holds cornmeal and the left cup holds drink mix.

**Target1:** The left cup builds sediment below.

**Target2:** The right cup builds sediment below.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting cornmeal vs drink mix; parent for converse `MS11j`.

### MS11g (skill=`liquid_miscibility_and_suspension_settling` | sub=`suspensions_settling_vs_true_solutions` | `jar_muddy_water_vs_iced_tea_settle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS11a` | parent=`MS11a`)

**Context1:** Mila keeps a jar of stirred muddy water untouched for hours.

**Context2:** Mila keeps a jar of stirred iced tea untouched for hours.

**Target1:** The jar settles with sediment below.

**Target2:** The jar stays uniform throughout.

Review: 11w / 11w; 6w / 5w. Matched synonym-predicate twin of `MS11a` replacing `leaves` with `keeps`.

### MS11h (skill=`liquid_miscibility_and_suspension_settling` | sub=`suspensions_settling_vs_true_solutions` | `cup_coffee_grounds_vs_instant_settle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS11b` | parent=`MS11b`)

**Context1:** Gavin stirs a pinch of coffee grounds in a cup of water, then lets it rest.

**Context2:** Gavin stirs a pinch of instant coffee in a cup of water, then lets it rest.

**Target1:** The cup does not stay uniform.

**Target2:** The cup does not collect grit.

Review: 16w / 16w; 6w / 6w. Matched negated-target twin of `MS11b` with zero negation words in either context.

### MS11i (skill=`liquid_miscibility_and_suspension_settling` | sub=`suspensions_settling_vs_true_solutions` | `bowl_chalk_dust_vs_table_salt_settle` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/5 | control=`tense` | tense=`past` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS11c` | parent=`MS11c`)

**Context1:** After stirring a pinch of chalk dust in a bowl of water, Tessa waited overnight.

**Context2:** After stirring a pinch of table salt in a bowl of water, Tessa waited overnight.

**Target1:** The bowl dropped pale powder below.

**Target2:** The bowl remained clear throughout.

Review: 15w / 15w; 6w / 5w. Matched past-tense twin of `MS11c`.

### MS11j (skill=`liquid_miscibility_and_suspension_settling` | sub=`suspensions_settling_vs_true_solutions` | `cups_cornmeal_vs_drink_mix_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS11f` | parent=`MS11f`)

**Context1:** Stirred lightly in water then rested, the left cup holds cornmeal and the right cup holds drink mix.

**Context2:** Stirred lightly in water then rested, the right cup holds cornmeal and the left cup holds drink mix.

**Target1:** The right cup stays evenly mixed.

**Target2:** The left cup stays evenly mixed.

Review: 18w / 18w; 6w / 6w. Matched converse-polarity twin of `MS11f` querying the true solution.

### MS12a (skill=`liquid_miscibility_and_suspension_settling` | sub=`reverse_miscibility_and_settling_diagnosis` | `jar_vinegar_vs_mineral_oil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:4/5 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Shaken with water and left still, the jar stays evenly blended.

**Context2:** Shaken with water and left still, the jar splits into two layers.

**Target1:** The jar holds vinegar.

**Target2:** The jar holds mineral oil.

Review: 11w / 12w; 4w / 5w. Reverse miscibility diagnosis contrasting vinegar vs mineral oil; parent for `MS12h`.

### MS12b (skill=`liquid_miscibility_and_suspension_settling` | sub=`reverse_miscibility_and_settling_diagnosis` | `jar_muddy_water_vs_juice_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Standing untouched for hours, the stirred jar settles silt along the bottom.

**Context2:** Standing untouched for hours, the stirred jar stays even from top to bottom.

**Target1:** The jar carries muddy water.

**Target2:** The jar carries apple juice.

Review: 12w / 13w; 5w / 5w. Reverse settling diagnosis contrasting muddy water vs apple juice; parent for past-tense `MS12i`.

### MS12c (skill=`liquid_miscibility_and_suspension_settling` | sub=`reverse_miscibility_and_settling_diagnosis` | `bottle_alcohol_vs_motor_oil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Stirred into a bottle of water, the liquid merges into one smooth layer.

**Context2:** Stirred into a bottle of water, the liquid separates into distinct pools.

**Target1:** The bottle stores rubbing alcohol.

**Target2:** The bottle stores motor oil.

Review: 13w / 12w; 5w / 5w. Reverse miscibility diagnosis contrasting rubbing alcohol vs motor oil.

### MS12d (skill=`liquid_miscibility_and_suspension_settling` | sub=`reverse_miscibility_and_settling_diagnosis` | `miscible_vs_immiscible_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`anonymous_substance`)

**Context1:** Shaken with water and rested, the pair stays blended as one.

**Context2:** Shaken with water and rested, the pair parts into two bands.

**Target1:** The liquids are miscible.

**Target2:** The liquids are immiscible.

Review: 11w / 11w; 4w / 4w. Reverse property diagnosis from staying blended vs separating.

### MS12e (skill=`liquid_miscibility_and_suspension_settling` | sub=`reverse_miscibility_and_settling_diagnosis` | `cup_chalk_dust_vs_salt_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/15, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stirred lightly in a cup of water then left overnight, the cup gathers white powder below.

**Context2:** Stirred lightly in a cup of water then left overnight, the cup stays clear throughout.

**Target1:** The cup received chalk dust.

**Target2:** The cup received table salt.

Review: 16w / 15w; 5w / 5w. Reverse suspension diagnosis contrasting chalk dust vs table salt.

### MS12f (skill=`liquid_miscibility_and_suspension_settling` | sub=`reverse_miscibility_and_settling_diagnosis` | `bottles_olive_oil_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Shaken with water then rested, the left bottle stays blended and the right bottle separates.

**Context2:** Shaken with water then rested, the right bottle stays blended and the left bottle separates.

**Target1:** The right bottle keeps olive oil.

**Target2:** The left bottle keeps olive oil.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) inferring which bottle holds olive oil; parent for `MS12g`.

### MS12g (skill=`liquid_miscibility_and_suspension_settling` | sub=`reverse_miscibility_and_settling_diagnosis` | `bottles_olive_oil_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`MS12f` | parent=`MS12f`)

**Context1:** Shaken with water then rested, the right bottle separates and the left bottle stays blended.

**Context2:** Shaken with water then rested, the left bottle separates and the right bottle stays blended.

**Target1:** The right bottle keeps olive oil.

**Target2:** The left bottle keeps olive oil.

Review: 15w / 15w; 6w / 6w. Strict mention-order twin of `MS12f`, preserving every word while naming the separating bottle first.

### MS12h (skill=`liquid_miscibility_and_suspension_settling` | sub=`reverse_miscibility_and_settling_diagnosis` | `jar_vinegar_vs_mineral_oil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:4/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`MS12a` | parent=`MS12a`)

**Context1:** Shaken with water and left still, the jar stays evenly blended.

**Context2:** Shaken with water and left still, the jar splits into two layers.

**Target1:** The jar contains vinegar.

**Target2:** The jar contains mineral oil.

Review: 11w / 12w; 4w / 5w. Matched target-synonym twin of `MS12a` holding contexts fixed.

### MS12i (skill=`liquid_miscibility_and_suspension_settling` | sub=`reverse_miscibility_and_settling_diagnosis` | `jar_muddy_water_vs_juice_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/5 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS12b` | parent=`MS12b`)

**Context1:** Standing untouched for hours, the stirred jar settled silt along the bottom.

**Context2:** Standing untouched for hours, the stirred jar stayed even from top to bottom.

**Target1:** The jar carried muddy water.

**Target2:** The jar carried apple juice.

Review: 12w / 13w; 5w / 5w. Matched past-tense twin of `MS12b`.

### MS13a (skill=`mixing_and_settling_dissociation` | sub=`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_chunk_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`MS13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`MS13b`)

**Context1:** Stirred in hot water then filtered, the left cup had chunky gravel and the right cup had fine table salt.

**Context2:** Stirred in hot water then filtered, the right cup had chunky gravel and the left cup had fine table salt.

**Target1:** The left filter catches solids.

**Target2:** The right filter catches solids.

Review: 20w / 20w; 5w / 5w. Grid `MS13` aligned cell (`chunky` aligns with caught solids, `fine` with passing), correct entity first; parent for `MS13g`.

### MS13b (skill=`mixing_and_settling_dissociation` | sub=`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_chunk_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`MS13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`MS13a`)

**Context1:** Stirred in hot water then filtered, the left cup had fine sawdust and the right cup had chunky rock salt.

**Context2:** Stirred in hot water then filtered, the right cup had fine sawdust and the left cup had chunky rock salt.

**Target1:** The left filter catches solids.

**Target2:** The right filter catches solids.

Review: 20w / 20w; 5w / 5w. Grid `MS13` conflicting cell (`fine` conflicts with caught solids, `chunky` with passing), correct entity first; parent for `MS13h`.

### MS13c (skill=`mixing_and_settling_dissociation` | sub=`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_sugar_cube_vs_chalk_dust` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Cora filters hot water stirred with a chunky sugar cube.

**Context2:** Cora filters hot water stirred with fine chalk dust.

**Target1:** The paper stays bare on top.

**Target2:** The paper collects grit on top.

Review: 10w / 9w; 6w / 6w. Conflicting dissociation contrasting chunky sugar cube vs fine chalk dust; parent for passive `MS13i`.

### MS13d (skill=`mixing_and_settling_dissociation` | sub=`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_candy_vs_coffee_grounds` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Malik pours hot water stirred with chunky hard candy through a coffee filter.

**Context2:** Malik pours hot water stirred with fine coffee grounds through a coffee filter.

**Target1:** The filter passes smooth liquid.

**Target2:** The filter traps dark grit.

Review: 13w / 13w; 5w / 5w. Conflicting dissociation contrasting chunky hard candy vs fine coffee grounds; parent for `MS13j`.

### MS13e (skill=`mixing_and_settling_dissociation` | sub=`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_bath_salts_vs_cinnamon` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Amara filters warm water stirred with chunky bath salts.

**Context2:** Amara filters warm water stirred with fine ground cinnamon.

**Target1:** The paper empties free of specks.

**Target2:** The paper holds damp specks.

Review: 9w / 9w; 6w / 5w. Conflicting dissociation contrasting chunky bath salts vs fine ground cinnamon.

### MS13f (skill=`mixing_and_settling_dissociation` | sub=`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_rock_salt_vs_cornmeal` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/8, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Caleb filters hot water stirred with chunky rock salt.

**Context2:** Caleb filters hot water stirred with fine cornmeal.

**Target1:** The filter drains clear water.

**Target2:** The filter gathers damp grit.

Review: 9w / 8w; 5w / 5w. Conflicting dissociation contrasting chunky rock salt vs fine cornmeal.

### MS13g (skill=`mixing_and_settling_dissociation` | sub=`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_chunk_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`MS13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`MS13a` | parent=`MS13a`)

**Context1:** Stirred in hot water then filtered, the right cup had fine table salt and the left cup had chunky gravel.

**Context2:** Stirred in hot water then filtered, the left cup had fine table salt and the right cup had chunky gravel.

**Target1:** The left filter catches solids.

**Target2:** The right filter catches solids.

Review: 20w / 20w; 5w / 5w. Grid `MS13` aligned cell, correct entity second.

### MS13h (skill=`mixing_and_settling_dissociation` | sub=`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_chunk_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`MS13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`MS13b` | parent=`MS13b`)

**Context1:** Stirred in hot water then filtered, the right cup had chunky rock salt and the left cup had fine sawdust.

**Context2:** Stirred in hot water then filtered, the left cup had chunky rock salt and the right cup had fine sawdust.

**Target1:** The left filter catches solids.

**Target2:** The right filter catches solids.

Review: 20w / 20w; 5w / 5w. Grid `MS13` conflicting cell, correct entity second.

### MS13i (skill=`mixing_and_settling_dissociation` | sub=`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_sugar_cube_vs_chalk_dust` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS13c` | parent=`MS13c`)

**Context1:** Hot water stirred with a chunky sugar cube is filtered by Cora.

**Context2:** Hot water stirred with fine chalk dust is filtered by Cora.

**Target1:** The paper stays bare on top.

**Target2:** The paper collects grit on top.

Review: 12w / 11w; 6w / 6w. Matched passive-voice twin of `MS13c` holding targets fixed.

### MS13j (skill=`mixing_and_settling_dissociation` | sub=`dissolved_chunks_vs_insoluble_powder_filtering` | `filter_candy_vs_coffee_grounds` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS13d` | parent=`MS13d`)

**Context1:** Malik drains hot water stirred with chunky hard candy through a coffee filter.

**Context2:** Malik drains hot water stirred with fine coffee grounds through a coffee filter.

**Target1:** The filter passes smooth liquid.

**Target2:** The filter traps dark grit.

Review: 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `MS13d` replacing `pours` with `drains`.

### MS14a (skill=`mixing_and_settling_dissociation` | sub=`sinking_yet_soluble_vs_floating_yet_insoluble` | `bowl_sinking_rock_salt_vs_floating_sawdust` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Sylvie stirs sinking rock salt in a bowl of water.

**Context2:** At camp, Sylvie stirs floating sawdust in a bowl of water.

**Target1:** The solid vanishes into water.

**Target2:** The solid remains visible inside.

Review: 12w / 11w; 5w / 5w. Conflicting dissociation contrasting sinking rock salt vs floating sawdust; parent for `MS14g`.

### MS14b (skill=`mixing_and_settling_dissociation` | sub=`sinking_yet_soluble_vs_floating_yet_insoluble` | `mug_sinking_cube_vs_floating_wood_chips` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Devon stirs a sinking sugar cube in a mug of water.

**Context2:** Devon stirs floating wood chips in a mug of water.

**Target1:** The solid dissolves completely.

**Target2:** The solid stays intact.

Review: 11w / 10w; 4w / 4w. Conflicting dissociation contrasting sinking sugar cube vs floating wood chips; zero context negation, parent for `MS14h`.

### MS14c (skill=`mixing_and_settling_dissociation` | sub=`sinking_yet_soluble_vs_floating_yet_insoluble` | `cup_sinking_candy_vs_floating_beads` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** By a bench, Jonah swirls sinking hard candy in a cup of water.

**Context2:** By a bench, Jonah swirls floating plastic beads in a cup of water.

**Target1:** The pieces shrink steadily away.

**Target2:** The pieces keep full size.

Review: 13w / 13w; 5w / 5w. Conflicting dissociation contrasting sinking hard candy vs floating plastic beads; parent for past-tense `MS14j`.

### MS14d (skill=`mixing_and_settling_dissociation` | sub=`sinking_yet_soluble_vs_floating_yet_insoluble` | `jar_sinking_bath_salts_vs_floating_cinnamon` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At a stall, Hana stirs sinking bath salts in a jar of water.

**Context2:** At a stall, Hana stirs floating ground cinnamon in a jar of water.

**Target1:** The scoop blends evenly away.

**Target2:** The scoop lingers visibly on top.

Review: 13w / 13w; 5w / 6w. Conflicting dissociation contrasting sinking bath salts vs floating ground cinnamon.

### MS14e (skill=`mixing_and_settling_dissociation` | sub=`sinking_yet_soluble_vs_floating_yet_insoluble` | `cup_sinking_brown_sugar_vs_floating_cotton` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At a fair, Ben stirs sinking brown sugar in a cup of water.

**Context2:** At a fair, Ben stirs a floating cotton ball in a cup of water.

**Target1:** The material disappears inside.

**Target2:** The material holds together.

Review: 13w / 14w; 4w / 4w. Conflicting dissociation contrasting sinking brown sugar vs floating cotton ball.

### MS14f (skill=`mixing_and_settling_dissociation` | sub=`sinking_yet_soluble_vs_floating_yet_insoluble` | `bowls_sinking_salt_vs_floating_sawdust_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stirred equally in water, the left bowl gets sinking table salt and the right gets floating sawdust.

**Context2:** Stirred equally in water, the right bowl gets sinking table salt and the left gets floating sawdust.

**Target1:** The left bowl turns clear.

**Target2:** The right bowl turns clear.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting sinking table salt vs floating sawdust; parent for converse `MS14i`.

### MS14g (skill=`mixing_and_settling_dissociation` | sub=`sinking_yet_soluble_vs_floating_yet_insoluble` | `bowl_sinking_rock_salt_vs_floating_sawdust` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS14a` | parent=`MS14a`)

**Context1:** At camp, Sylvie stirs sinking rock salt in a bowl of water.

**Context2:** At camp, Sylvie stirs floating sawdust in a bowl of water.

**Target1:** The solid disappears into water.

**Target2:** The solid stays visible inside.

Review: 12w / 11w; 5w / 5w. Matched target-synonym twin of `MS14a` holding contexts fixed.

### MS14h (skill=`mixing_and_settling_dissociation` | sub=`sinking_yet_soluble_vs_floating_yet_insoluble` | `mug_sinking_cube_vs_floating_wood_chips` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS14b` | parent=`MS14b`)

**Context1:** Devon stirs a sinking sugar cube in a mug of water.

**Context2:** Devon stirs floating wood chips in a mug of water.

**Target1:** The solid does not stay intact.

**Target2:** The solid does not dissolve away.

Review: 11w / 10w; 6w / 6w. Matched negated-target twin of `MS14b` with zero negation words in either context.

### MS14i (skill=`mixing_and_settling_dissociation` | sub=`sinking_yet_soluble_vs_floating_yet_insoluble` | `bowls_sinking_salt_vs_floating_sawdust_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS14f` | parent=`MS14f`)

**Context1:** Stirred equally in water, the left bowl gets sinking table salt and the right gets floating sawdust.

**Context2:** Stirred equally in water, the right bowl gets sinking table salt and the left gets floating sawdust.

**Target1:** The right bowl keeps solid specks.

**Target2:** The left bowl keeps solid specks.

Review: 17w / 17w; 6w / 6w. Matched converse-polarity twin of `MS14f` querying the undissolved bowl.

### MS14j (skill=`mixing_and_settling_dissociation` | sub=`sinking_yet_soluble_vs_floating_yet_insoluble` | `cup_sinking_candy_vs_floating_beads` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS14c` | parent=`MS14c`)

**Context1:** By a bench, Jonah swirled sinking hard candy in a cup of water.

**Context2:** By a bench, Jonah swirled floating plastic beads in a cup of water.

**Target1:** The pieces shrank steadily away.

**Target2:** The pieces kept full size.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `MS14c`.

### MS15a (skill=`mixing_and_settling_dissociation` | sub=`clear_oils_and_shaking_vs_true_miscibility` | `jar_cranberry_vs_clear_mineral_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Eva shakes dark cranberry juice with water in a jar, then rests it.

**Context2:** Eva shakes clear mineral oil with water in a jar, then rests it.

**Target1:** The mixture stays evenly blended.

**Target2:** The mixture splits into layers.

Review: 13w / 13w; 5w / 5w. Conflicting dissociation contrasting dark cranberry juice vs clear mineral oil; parent for `MS15g`.

### MS15b (skill=`mixing_and_settling_dissociation` | sub=`clear_oils_and_shaking_vs_true_miscibility` | `bottle_coffee_vs_clear_baby_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** In a cart bottle, a clerk shakes dark black coffee with water, then waits.

**Context2:** In a cart bottle, a clerk shakes clear baby oil with water, then waits.

**Target1:** The bottle holds one smooth phase.

**Target2:** The bottle separates into two bands.

Review: 14w / 14w; 6w / 6w. Conflicting dissociation contrasting dark black coffee vs clear baby oil; zero context negation, parent for `MS15h`.

### MS15c (skill=`mixing_and_settling_dissociation` | sub=`clear_oils_and_shaking_vs_true_miscibility` | `jar_black_ink_vs_paint_thinner` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A painter shakes dark black ink with water in a jar, then pauses.

**Context2:** A painter shakes clear paint thinner with water in a jar, then pauses.

**Target1:** The jar remains uniformly mixed.

**Target2:** The jar divides into layers.

Review: 13w / 13w; 5w / 5w. Conflicting dissociation contrasting dark black ink vs clear paint thinner; parent for past-tense `MS15i`.

### MS15d (skill=`mixing_and_settling_dissociation` | sub=`clear_oils_and_shaking_vs_true_miscibility` | `camp_apple_juice_vs_cooking_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** At camp, a hiker shakes tinted apple juice with water, then sets it still.

**Context2:** At camp, a hiker shakes clear cooking oil with water, then sets it still.

**Target1:** The liquid keeps one uniform shade.

**Target2:** The liquid parts into sharp bands.

Review: 14w / 14w; 6w / 6w. Conflicting dissociation contrasting tinted apple juice vs clear cooking oil.

### MS15e (skill=`mixing_and_settling_dissociation` | sub=`clear_oils_and_shaking_vs_true_miscibility` | `cooler_iced_tea_vs_sesame_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** By a cooler, a coach shakes dark iced tea with water, then rests it.

**Context2:** By a cooler, a coach shakes pale sesame oil with water, then rests it.

**Target1:** The blend merges evenly throughout.

**Target2:** The blend breaks back apart.

Review: 14w / 14w; 5w / 5w. Conflicting dissociation contrasting dark iced tea vs pale sesame oil.

### MS15f (skill=`mixing_and_settling_dissociation` | sub=`clear_oils_and_shaking_vs_true_miscibility` | `jars_choc_milk_vs_mineral_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Shaken with water then rested, the left jar holds dark chocolate milk and the right holds clear mineral oil.

**Context2:** Shaken with water then rested, the right jar holds dark chocolate milk and the left holds clear mineral oil.

**Target1:** The left jar continues smoothly mixed.

**Target2:** The right jar continues smoothly mixed.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting dark chocolate milk vs clear mineral oil.

### MS15g (skill=`mixing_and_settling_dissociation` | sub=`clear_oils_and_shaking_vs_true_miscibility` | `jar_cranberry_vs_clear_mineral_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`MS15a` | parent=`MS15a`)

**Context1:** Eva mixes dark cranberry juice with water in a jar, then rests it.

**Context2:** Eva mixes clear mineral oil with water in a jar, then rests it.

**Target1:** The mixture stays evenly blended.

**Target2:** The mixture splits into layers.

Review: 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `MS15a` replacing `shakes` with `mixes`.

### MS15h (skill=`mixing_and_settling_dissociation` | sub=`clear_oils_and_shaking_vs_true_miscibility` | `bottle_coffee_vs_clear_baby_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`MS15b` | parent=`MS15b`)

**Context1:** In a cart bottle, a clerk shakes dark black coffee with water, then waits.

**Context2:** In a cart bottle, a clerk shakes clear baby oil with water, then waits.

**Target1:** The bottle does not split apart.

**Target2:** The bottle does not stay smooth.

Review: 14w / 14w; 6w / 6w. Matched negated-target twin of `MS15b` with zero negation words in either context.

### MS15i (skill=`mixing_and_settling_dissociation` | sub=`clear_oils_and_shaking_vs_true_miscibility` | `jar_black_ink_vs_paint_thinner` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`MS15c` | parent=`MS15c`)

**Context1:** A painter shook dark black ink with water in a jar, then paused.

**Context2:** A painter shook clear paint thinner with water in a jar, then paused.

**Target1:** The jar remained uniformly mixed.

**Target2:** The jar divided into layers.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `MS15c`.

### MS16a (skill=`mixing_and_settling_dissociation` | sub=`hot_stirred_water_vs_insoluble_solids` | `water_heat_agitation_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`MS16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`MS16b`)

**Context1:** In water, the hot stirred left cup holds brown sugar and the cold still right cup holds gravel.

**Context2:** In water, the hot stirred right cup holds brown sugar and the cold still left cup holds gravel.

**Target1:** The left solid dissolves away.

**Target2:** The right solid dissolves away.

Review: 18w / 18w; 5w / 5w. Grid `MS16` aligned cell (`hot stirred` aligns with dissolving, `cold still` with staying solid), correct entity first; parent for `MS16g`.

### MS16b (skill=`mixing_and_settling_dissociation` | sub=`hot_stirred_water_vs_insoluble_solids` | `water_heat_agitation_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`MS16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`MS16a`)

**Context1:** In water, the cold still left cup holds table salt and the hot stirred right cup holds dry sand.

**Context2:** In water, the cold still right cup holds table salt and the hot stirred left cup holds dry sand.

**Target1:** The left solid dissolves away.

**Target2:** The right solid dissolves away.

Review: 19w / 19w; 5w / 5w. Grid `MS16` conflicting cell (`cold still` conflicts with dissolving, `hot stirred` with staying solid), correct entity first; parent for `MS16h`.

### MS16c (skill=`mixing_and_settling_dissociation` | sub=`hot_stirred_water_vs_insoluble_solids` | `pinch_powdered_sugar_vs_dry_sand` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In cool still water, a pinch of powdered sugar rests.

**Context2:** In hot stirred water, a pinch of dry sand swirls.

**Target1:** The pinch slowly vanishes.

**Target2:** The pinch remains solid.

Review: 10w / 10w; 4w / 4w. Conflicting dissociation contrasting cool still powdered sugar vs hot stirred dry sand; parent for `MS16i`.

### MS16d (skill=`mixing_and_settling_dissociation` | sub=`hot_stirred_water_vs_insoluble_solids` | `pinch_drink_mix_vs_chalk_dust` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In cool still water, a pinch of drink mix sits.

**Context2:** In boiling stirred water, a pinch of chalk dust swirls.

**Target1:** The scoop blends evenly away.

**Target2:** The scoop lingers as grit.

Review: 10w / 10w; 5w / 5w. Conflicting dissociation contrasting cool still drink mix vs boiling stirred chalk dust.

### MS16e (skill=`mixing_and_settling_dissociation` | sub=`hot_stirred_water_vs_insoluble_solids` | `pinch_instant_coffee_vs_grounds` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In cool still water, a pinch of instant coffee rests.

**Context2:** In hot stirred water, a pinch of coffee grounds swirls.

**Target1:** The granules slowly disappear.

**Target2:** The granules stay gritty.

Review: 10w / 10w; 4w / 4w. Conflicting dissociation contrasting cool still instant coffee vs hot stirred coffee grounds.

### MS16f (skill=`mixing_and_settling_dissociation` | sub=`hot_stirred_water_vs_insoluble_solids` | `jars_bath_salts_vs_beads_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In water, the cold still left jar holds bath salts and the hot stirred right jar holds plastic beads.

**Context2:** In water, the cold still right jar holds bath salts and the hot stirred left jar holds plastic beads.

**Target1:** The left solids break down.

**Target2:** The right solids break down.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting cold still bath salts vs hot stirred plastic beads; parent for converse `MS16j`.

### MS16g (skill=`mixing_and_settling_dissociation` | sub=`hot_stirred_water_vs_insoluble_solids` | `water_heat_agitation_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`grid_mention_order` | grid=`MS16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`MS16a` | parent=`MS16a`)

**Context1:** In water, the cold still right cup holds gravel and the hot stirred left cup holds brown sugar.

**Context2:** In water, the cold still left cup holds gravel and the hot stirred right cup holds brown sugar.

**Target1:** The left solid dissolves away.

**Target2:** The right solid dissolves away.

Review: 18w / 18w; 5w / 5w. Grid `MS16` aligned cell, correct entity second.

### MS16h (skill=`mixing_and_settling_dissociation` | sub=`hot_stirred_water_vs_insoluble_solids` | `water_heat_agitation_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`grid_mention_order` | grid=`MS16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`MS16b` | parent=`MS16b`)

**Context1:** In water, the hot stirred right cup holds dry sand and the cold still left cup holds table salt.

**Context2:** In water, the hot stirred left cup holds dry sand and the cold still right cup holds table salt.

**Target1:** The left solid dissolves away.

**Target2:** The right solid dissolves away.

Review: 19w / 19w; 5w / 5w. Grid `MS16` conflicting cell, correct entity second.

### MS16i (skill=`mixing_and_settling_dissociation` | sub=`hot_stirred_water_vs_insoluble_solids` | `pinch_powdered_sugar_vs_dry_sand` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS16c` | parent=`MS16c`)

**Context1:** In cool still water, a pinch of powdered sugar rests.

**Context2:** In hot stirred water, a pinch of dry sand swirls.

**Target1:** The pinch slowly disappears.

**Target2:** The pinch stays solid.

Review: 10w / 10w; 4w / 4w. Matched target-synonym twin of `MS16c` holding contexts fixed.

### MS16j (skill=`mixing_and_settling_dissociation` | sub=`hot_stirred_water_vs_insoluble_solids` | `jars_bath_salts_vs_beads_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`MS16f` | parent=`MS16f`)

**Context1:** In water, the cold still left jar holds bath salts and the hot stirred right jar holds plastic beads.

**Context2:** In water, the cold still right jar holds bath salts and the hot stirred left jar holds plastic beads.

**Target1:** The right solids stay intact.

**Target2:** The left solids stay intact.

Review: 19w / 19w; 5w / 5w. Matched converse-polarity twin of `MS16f` querying the undissolved solids.

## Family: `thermal_conduction_and_heat_response` (96 scenes, 150 pairs)

### TC01a (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `pot_spoon_steel_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** On a hot stove, Maya leaves a steel spoon inside a boiling pot.

**Context2:** On a hot stove, Maya leaves an oak wood spoon inside a boiling pot.

**Target1:** The spoon handle turns painfully hot.

**Target2:** The spoon handle stays comfortably cool.

Review: 13w / 14w; 6w / 6w. Household stove contrast between steel vs oak wood spoon handle; parent for passive `TC01h`.

### TC01b (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `campfire_kettle_aluminum_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Above hot campfire coals, Owen sets a kettle with an aluminum handle.

**Context2:** Above hot campfire coals, Owen sets a kettle with a silicone handle.

**Target1:** The kettle handle heats rapidly.

**Target2:** The kettle handle remains safe.

Review: 12w / 12w; 5w / 5w. Campfire kettle contrast between aluminum vs silicone handle; parent for `TC01i`.

### TC01c (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `burner_pan_iron_vs_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A smith rests a pan with an iron handle over a hot burner.

**Context2:** A smith rests a pan with a rubber handle over a hot burner.

**Target1:** The pan handle scorches bare fingers.

**Target2:** The pan handle spares bare fingers.

Review: 13w / 13w; 6w / 6w. Workshop burner contrast between iron vs rubber pan handle.

### TC01d (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `cocoa_stirrer_copper_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At a rink stand, Mia dips a copper stirrer into hot cocoa.

**Context2:** At a rink stand, Mia dips a hard plastic stirrer into hot cocoa.

**Target1:** The stirrer handle feels searing.

**Target2:** The stirrer handle feels cool.

Review: 12w / 13w; 5w / 5w. Rink-stand hot cocoa contrast between copper vs hard plastic stirrer.

### TC01e (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `broth_skimmer_aluminum_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A street vendor steeps an aluminum skimmer inside boiling broth.

**Context2:** A street vendor steeps a ceramic skimmer inside boiling broth.

**Target1:** The skimmer handle absorbs fierce heat.

**Target2:** The skimmer handle resists fierce heat.

Review: 10w / 10w; 6w / 6w. Street-cart broth contrast between aluminum vs ceramic skimmer handle.

### TC01f (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `soup_ladles_brass_vs_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Steeping equally in hot soup, the left ladle is brass and the right ladle is hard plastic.

**Context2:** Steeping equally in hot soup, the right ladle is brass and the left ladle is hard plastic.

**Target1:** The left ladle handle warms first.

**Target2:** The right ladle handle warms first.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting brass vs hard plastic ladle; parent for `TC01g`.

### TC01g (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `soup_ladles_brass_vs_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC01f` | parent=`TC01f`)

**Context1:** Steeping equally in hot soup, the right ladle is hard plastic and the left ladle is brass.

**Context2:** Steeping equally in hot soup, the left ladle is hard plastic and the right ladle is brass.

**Target1:** The left ladle handle warms first.

**Target2:** The right ladle handle warms first.

Review: 17w / 17w; 6w / 6w. Strict mention-order twin of `TC01f`, preserving every word while naming hard plastic first.

### TC01h (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `pot_spoon_steel_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC01a` | parent=`TC01a`)

**Context1:** Inside a boiling pot on a hot stove, a steel spoon is left by Maya.

**Context2:** Inside a boiling pot on a hot stove, an oak wood spoon is left by Maya.

**Target1:** The spoon handle turns painfully hot.

**Target2:** The spoon handle stays comfortably cool.

Review: 15w / 16w; 6w / 6w. Matched passive-voice twin of `TC01a`.

### TC01i (skill=`solid_thermal_conduction_and_handles` | sub=`hot_pot_and_tool_handles` | `campfire_kettle_aluminum_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC01b` | parent=`TC01b`)

**Context1:** Above hot campfire coals, Owen sets a kettle with an aluminum handle.

**Context2:** Above hot campfire coals, Owen sets a kettle with a silicone handle.

**Target1:** The kettle handle grows scorching.

**Target2:** The kettle handle keeps cool.

Review: 12w / 12w; 5w / 5w. Matched target-synonym twin of `TC01b` holding contexts fixed.

### TC02a (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `kettle_pad_aluminum_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Noah sets a hot kettle on an aluminum pad over a table.

**Context2:** Noah sets a hot kettle on a silicone pad over a table.

**Target1:** The table beneath turns hot fast.

**Target2:** The table beneath stays cool.

Review: 12w / 12w; 6w / 5w. Household table pad contrast between aluminum vs silicone; parent for `TC02g`.

### TC02b (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `mug_wrap_foil_vs_cotton_cloth` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Sara grips a boiling mug through a folded sheet of aluminum foil.

**Context2:** At camp, Sara grips a boiling mug through a folded sheet of cotton cloth.

**Target1:** Her palm feels sudden heat.

**Target2:** Her palm remains safely cool.

Review: 14w / 14w; 5w / 5w. Camp mug grip contrast between folded aluminum foil vs cotton cloth; zero context negation, parent for `TC02h`.

### TC02c (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `tray_mat_copper_vs_felt` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A baker slides a hot tray onto a thick copper mat over a bench.

**Context2:** A baker slides a hot tray onto a thick felt mat over a bench.

**Target1:** The bench top warms rapidly.

**Target2:** The bench top escapes the heat.

Review: 14w / 14w; 5w / 6w. Bakery bench mat contrast between thick copper vs felt mat.

### TC02d (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `flask_sleeve_steel_vs_leather` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At a track meet, Ben lifts a hot flask inside a thin steel sleeve.

**Context2:** At a track meet, Ben lifts a hot flask inside a thin leather sleeve.

**Target1:** Heat passes through the sleeve.

**Target2:** Heat halts inside the sleeve.

Review: 14w / 14w; 5w / 5w. Track-meet flask contrast between thin steel vs leather sleeve.

### TC02e (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `pan_plate_iron_vs_cardboard` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under a hot pan, a street cook slips a flat iron plate above a crate.

**Context2:** Under a hot pan, a street cook slips a flat cardboard plate above a crate.

**Target1:** The crate surface heats fast.

**Target2:** The crate surface keeps cool.

Review: 15w / 15w; 5w / 5w. Street-cook crate contrast between flat iron vs cardboard plate.

### TC02f (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `counter_pads_copper_vs_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:7/7 | tier=`binding_control` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under equally hot bowls on a counter, the left pad is copper and the right pad is foam sponge.

**Context2:** Under equally hot bowls on a counter, the right pad is copper and the left pad is foam sponge.

**Target1:** The left spot beneath grows hot first.

**Target2:** The right spot beneath grows hot first.

Review: 19w / 19w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting copper vs foam sponge pad; parent for converse `TC02i`.

### TC02g (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `kettle_pad_aluminum_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC02a` | parent=`TC02a`)

**Context1:** Noah places a hot kettle on an aluminum pad over a table.

**Context2:** Noah places a hot kettle on a silicone pad over a table.

**Target1:** The table beneath turns hot fast.

**Target2:** The table beneath stays cool.

Review: 12w / 12w; 6w / 5w. Matched synonym-predicate twin of `TC02a` replacing `sets` with `places`.

### TC02h (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `mug_wrap_foil_vs_cotton_cloth` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC02b` | parent=`TC02b`)

**Context1:** At camp, Sara grips a boiling mug through a folded sheet of aluminum foil.

**Context2:** At camp, Sara grips a boiling mug through a folded sheet of cotton cloth.

**Target1:** Her skin does not keep cool.

**Target2:** Her skin does not grow hot.

Review: 14w / 14w; 6w / 6w. Matched negated-target twin of `TC02b` with zero negation words in either context.

### TC02i (skill=`solid_thermal_conduction_and_handles` | sub=`heat_passing_through_mats_and_walls` | `counter_pads_copper_vs_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC02f` | parent=`TC02f`)

**Context1:** Under equally hot bowls on a counter, the left pad is copper and the right pad is foam sponge.

**Context2:** Under equally hot bowls on a counter, the right pad is copper and the left pad is foam sponge.

**Target1:** The right spot beneath remains cool.

**Target2:** The left spot beneath remains cool.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity twin of `TC02f` querying the cooler counter spot.

### TC03a (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `boiling_bar_copper_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:6/5 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Eli dips one end of a copper bar into boiling water.

**Context2:** Eli dips one end of an oak wood bar into boiling water.

**Target1:** The dry end warms up fast.

**Target2:** The dry end stays cool.

Review: 11w / 12w; 6w / 5w. Household boiling-water bar contrast between copper vs oak wood; parent for `TC03g`.

### TC03b (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `kettle_rod_aluminum_vs_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp, Nora holds one tip of an aluminum rod inside a hot kettle.

**Context2:** At camp, Nora holds one tip of a rubber rod inside a hot kettle.

**Target1:** The outer tip grows hot quickly.

**Target2:** The outer tip remains cool.

Review: 14w / 14w; 6w / 5w. Camp kettle rod contrast between aluminum vs rubber; zero context negation, parent for `TC03h`.

### TC03c (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `hot_plate_strip_steel_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At a bench, Owen places one edge of a steel strip on a hot plate.

**Context2:** At a bench, Owen places one edge of a ceramic strip on a hot plate.

**Target1:** The opposite edge turns scorching fast.

**Target2:** The opposite edge keeps cool.

Review: 15w / 15w; 6w / 5w. Workshop hot-plate contrast between steel vs ceramic strip; parent for past-tense `TC03i`.

### TC03d (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `hot_water_strip_brass_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** By a field stand, Zara plunges one end of a brass strip into hot water.

**Context2:** By a field stand, Zara plunges one end of a hard plastic strip into hot water.

**Target1:** Heat travels along the whole strip.

**Target2:** Heat halts near the wet end.

Review: 15w / 16w; 6w / 6w. Field-stand hot-water contrast between brass vs hard plastic strip.

### TC03e (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `burner_bar_iron_vs_brick` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A vendor rests one side of an iron bar against a hot burner.

**Context2:** A vendor rests one side of a brick bar against a hot burner.

**Target1:** The far side heats within seconds.

**Target2:** The far side resists the heat.

Review: 13w / 13w; 6w / 6w. Street-vendor hot-burner contrast between iron vs brick bar.

### TC03f (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `boiling_rods_copper_vs_oak_wood_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Dipped equally into boiling water, the left rod is copper and the right rod is oak wood.

**Context2:** Dipped equally into boiling water, the right rod is copper and the left rod is oak wood.

**Target1:** The left top tip feels hot first.

**Target2:** The right top tip feels hot first.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting copper vs oak wood rods; parent for converse `TC03j`.

### TC03g (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `boiling_bar_copper_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC03a` | parent=`TC03a`)

**Context1:** Eli lowers one end of a copper bar into boiling water.

**Context2:** Eli lowers one end of an oak wood bar into boiling water.

**Target1:** The dry end warms up fast.

**Target2:** The dry end stays cool.

Review: 11w / 12w; 6w / 5w. Matched synonym-predicate twin of `TC03a` replacing `dips` with `lowers`.

### TC03h (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `kettle_rod_aluminum_vs_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC03b` | parent=`TC03b`)

**Context1:** At camp, Nora holds one tip of an aluminum rod inside a hot kettle.

**Context2:** At camp, Nora holds one tip of a rubber rod inside a hot kettle.

**Target1:** The outer tip does not stay cool.

**Target2:** The outer tip does not turn hot.

Review: 14w / 14w; 7w / 7w. Matched negated-target twin of `TC03b` with zero negation words in either context.

### TC03i (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `hot_plate_strip_steel_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC03c` | parent=`TC03c`)

**Context1:** At a bench, Owen placed one edge of a steel strip on a hot plate.

**Context2:** At a bench, Owen placed one edge of a ceramic strip on a hot plate.

**Target1:** The opposite edge turned scorching fast.

**Target2:** The opposite edge kept cool.

Review: 15w / 15w; 6w / 5w. Matched past-tense twin of `TC03c`.

### TC03j (skill=`solid_thermal_conduction_and_handles` | sub=`conduction_along_heated_rods_and_plates` | `boiling_rods_copper_vs_oak_wood_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC03f` | parent=`TC03f`)

**Context1:** Dipped equally into boiling water, the left rod is copper and the right rod is oak wood.

**Context2:** Dipped equally into boiling water, the right rod is copper and the left rod is oak wood.

**Target1:** The right top tip stays cool.

**Target2:** The left top tip stays cool.

Review: 17w / 17w; 6w / 6w. Matched converse-polarity twin of `TC03f` querying the cool rod tip.

### TC04a (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `tea_spoon_steel_vs_oak_wood_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Set in hot tea, the spoon handle turns scorching within seconds.

**Context2:** Set in hot tea, the spoon handle stays cool for minutes.

**Target1:** The spoon consists of steel.

**Target2:** The spoon consists of oak wood.

Review: 11w / 11w; 5w / 6w. Reverse spoon-material diagnosis contrasting steel vs oak wood; parent for `TC04h`.

### TC04b (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `kettle_pad_aluminum_vs_silicone_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:4/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under a hot camp kettle, a thin pad passes heat straight to the table.

**Context2:** Under a hot camp kettle, a thin pad keeps the table beneath cool.

**Target1:** The pad uses aluminum.

**Target2:** The pad uses silicone.

Review: 14w / 13w; 4w / 4w. Reverse camp-pad diagnosis contrasting aluminum vs silicone; parent for past-tense `TC04i`.

### TC04c (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `hot_plate_bar_copper_vs_ceramic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:7/7 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** With one tip on a hot plate, a bar heats rapidly at its opposite tip.

**Context2:** With one tip on a hot plate, a bar stays cool at its opposite tip.

**Target1:** The hot plate heats a copper bar.

**Target2:** The hot plate heats a ceramic bar.

Review: 15w / 15w; 7w / 7w. Reverse heated-bar diagnosis contrasting copper vs ceramic.

### TC04d (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `sleeve_conductor_vs_insulator_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Held around a boiling flask, a thin sleeve sends heat straight to the hand.

**Context2:** Held around a boiling flask, a thin sleeve shields the hand from heat.

**Target1:** The sleeve carries heat easily.

**Target2:** The sleeve blocks heat well.

Review: 14w / 13w; 5w / 5w. Reverse thermal-conduction property diagnosis for an anonymous sleeve.

### TC04e (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `soup_skimmer_iron_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/14, T:7/8 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Resting in a pot of boiling soup, the skimmer handle turns too hot to touch.

**Context2:** Resting in a pot of boiling soup, the skimmer handle stays cool to touch.

**Target1:** The soup pot holds an iron skimmer.

**Target2:** The soup pot holds a hard plastic skimmer.

Review: 15w / 14w; 7w / 8w. Reverse street-soup skimmer diagnosis contrasting iron vs hard plastic.

### TC04f (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `boiling_rods_brass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Dipped equally in boiling water, the left rod warms fast and the right rod stays cool.

**Context2:** Dipped equally in boiling water, the right rod warms fast and the left rod stays cool.

**Target1:** The left rod is brass.

**Target2:** The right rod is brass.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) diagnosing which rod is brass; parent for `TC04g`.

### TC04g (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `boiling_rods_brass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC04f` | parent=`TC04f`)

**Context1:** Dipped equally in boiling water, the right rod stays cool and the left rod warms fast.

**Context2:** Dipped equally in boiling water, the left rod stays cool and the right rod warms fast.

**Target1:** The left rod is brass.

**Target2:** The right rod is brass.

Review: 16w / 16w; 5w / 5w. Strict mention-order twin of `TC04f`, preserving every word while naming the cool rod first.

### TC04h (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `tea_spoon_steel_vs_oak_wood_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC04a` | parent=`TC04a`)

**Context1:** Set in hot tea, the spoon handle turns scorching within seconds.

**Context2:** Set in hot tea, the spoon handle stays cool for minutes.

**Target1:** The spoon is made of steel.

**Target2:** The spoon is made of oak wood.

Review: 11w / 11w; 6w / 7w. Matched target-synonym twin of `TC04a` holding contexts fixed.

### TC04i (skill=`solid_thermal_conduction_and_handles` | sub=`reverse_thermal_conductor_diagnosis` | `kettle_pad_aluminum_vs_silicone_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:4/4 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC04b` | parent=`TC04b`)

**Context1:** Under a hot camp kettle, a thin pad passed heat straight to the table.

**Context2:** Under a hot camp kettle, a thin pad kept the table beneath cool.

**Target1:** The pad used aluminum.

**Target2:** The pad used silicone.

Review: 14w / 13w; 4w / 4w. Matched past-tense twin of `TC04b`.

### TC05a (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `block_touch_steel_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** In a cool room, Nora presses her bare palm onto a flat steel block.

**Context2:** In a cool room, Nora presses her bare palm onto a flat oak wood block.

**Target1:** The block feels sharply cold.

**Target2:** The block feels mildly cool.

Review: 14w / 15w; 5w / 5w. Cool-room contact contrast between steel vs oak wood block; parent for passive `TC05h`.

### TC05b (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `tray_wrist_copper_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** On a cool morning at camp, Leo rests his palm on a copper tray.

**Context2:** On a cool morning at camp, Leo rests his palm on a silicone tray.

**Target1:** His palm drops warmth fast.

**Target2:** His palm retains warmth well.

Review: 14w / 14w; 5w / 5w. Cool-morning camp contrast between copper vs silicone tray; parent for `TC05i`.

### TC05c (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `shop_bar_iron_vs_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In a cool shop, a mechanic grips an iron bar with bare fingers.

**Context2:** In a cool shop, a mechanic grips a rubber bar with bare fingers.

**Target1:** His fingers turn cold quickly.

**Target2:** His fingers stay warm easily.

Review: 13w / 13w; 5w / 5w. Cool-shop contrast between iron vs rubber bar.

### TC05d (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `gym_pole_brass_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** In a cool gym, Mia holds a brass pole with bare fingers.

**Context2:** In a cool gym, Mia holds a hard plastic pole with bare fingers.

**Target1:** The pole pulls heat rapidly.

**Target2:** The pole keeps skin comfortable.

Review: 12w / 13w; 5w / 5w. Cool-gym contrast between brass vs hard plastic pole.

### TC05e (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `station_counter_aluminum_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At a cool station, Omar leans his wrist on an aluminum counter.

**Context2:** At a cool station, Omar leans his wrist on a ceramic counter.

**Target1:** His skin cools down abruptly.

**Target2:** His skin remains fairly warm.

Review: 12w / 12w; 5w / 5w. Cool-station counter contrast between aluminum vs ceramic.

### TC05f (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `benches_aluminum_vs_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Sitting indoors at room temperature, the left bench is aluminum and the right bench is hard plastic.

**Context2:** Sitting indoors at room temperature, the right bench is aluminum and the left bench is hard plastic.

**Target1:** The left bench chills bare skin faster.

**Target2:** The right bench chills bare skin faster.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`left` ↔ `right`) contrasting aluminum vs hard plastic bench; parent for `TC05g`.

### TC05g (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `benches_aluminum_vs_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC05f` | parent=`TC05f`)

**Context1:** Sitting indoors at room temperature, the right bench is hard plastic and the left bench is aluminum.

**Context2:** Sitting indoors at room temperature, the left bench is hard plastic and the right bench is aluminum.

**Target1:** The left bench chills bare skin faster.

**Target2:** The right bench chills bare skin faster.

Review: 17w / 17w; 7w / 7w. Strict mention-order twin of `TC05f`, preserving every word while naming hard plastic first.

### TC05h (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `block_touch_steel_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC05a` | parent=`TC05a`)

**Context1:** In a cool room, a flat steel block is pressed by Nora's bare palm.

**Context2:** In a cool room, a flat oak wood block is pressed by Nora's bare palm.

**Target1:** The block feels sharply cold.

**Target2:** The block feels mildly cool.

Review: 14w / 15w; 5w / 5w. Matched passive-voice twin of `TC05a`.

### TC05i (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_feel` | `tray_wrist_copper_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC05b` | parent=`TC05b`)

**Context1:** On a cool morning at camp, Leo rests his palm on a copper tray.

**Context2:** On a cool morning at camp, Leo rests his palm on a silicone tray.

**Target1:** His palm loses warmth rapidly.

**Target2:** His palm keeps warmth well.

Review: 14w / 14w; 5w / 5w. Matched target-synonym twin of `TC05b` holding contexts fixed.

### TC06a (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `plate_ice_copper_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At room temperature, Leo places an ice cube onto a flat copper plate.

**Context2:** At room temperature, Leo places an ice cube onto a flat oak wood plate.

**Target1:** The ice melts into water rapidly.

**Target2:** The ice stays solid at first.

Review: 13w / 14w; 6w / 6w. Room-temperature plate contrast between copper vs oak wood; parent for `TC06g`.

### TC06b (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `tray_ice_steel_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At camp at room temperature, Priya sets an ice cube onto a steel tray.

**Context2:** At camp at room temperature, Priya sets an ice cube onto a silicone tray.

**Target1:** The cube turns to water fast.

**Target2:** The cube remains solid at first.

Review: 14w / 14w; 6w / 6w. Camp tray contrast between steel vs silicone at room temperature; zero context negation, parent for `TC06h`.

### TC06c (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `slab_ice_iron_vs_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** At room temperature, a worker lays an ice cube on an iron slab.

**Context2:** At room temperature, a worker lays an ice cube on a rubber slab.

**Target1:** The ice shrinks into a puddle.

**Target2:** The ice keeps a sharp edge.

Review: 13w / 13w; 6w / 6w. Workshop slab contrast between iron vs rubber at room temperature.

### TC06d (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `bench_ice_brass_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** By a gym bench at room temperature, Zara drops an ice cube onto brass.

**Context2:** By a gym bench at room temperature, Zara drops an ice cube onto hard plastic.

**Target1:** The cube softens into water fast.

**Target2:** The cube holds firm at first.

Review: 14w / 15w; 6w / 6w. Gym-bench contrast between brass vs hard plastic at room temperature.

### TC06e (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `dish_ice_aluminum_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At a market stand at room temperature, Jude rests an ice cube on an aluminum dish.

**Context2:** At a market stand at room temperature, Jude rests an ice cube on a ceramic dish.

**Target1:** The cube pools across the dish.

**Target2:** The cube sits intact at first.

Review: 16w / 16w; 6w / 6w. Market-stand dish contrast between aluminum vs ceramic at room temperature.

### TC06f (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `blocks_ice_aluminum_vs_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Holding ice at room temperature, the left block is aluminum and the right block is foam sponge.

**Context2:** Holding ice at room temperature, the right block is aluminum and the left block is foam sponge.

**Target1:** The left ice cube thaws first.

**Target2:** The right ice cube thaws first.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting aluminum vs foam sponge block; parent for converse `TC06i`.

### TC06g (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `plate_ice_copper_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC06a` | parent=`TC06a`)

**Context1:** At room temperature, Leo sets an ice cube onto a flat copper plate.

**Context2:** At room temperature, Leo sets an ice cube onto a flat oak wood plate.

**Target1:** The ice melts into water rapidly.

**Target2:** The ice stays solid at first.

Review: 13w / 14w; 6w / 6w. Matched synonym-predicate twin of `TC06a` replacing `places` with `sets`.

### TC06h (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `tray_ice_steel_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:7/7 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC06b` | parent=`TC06b`)

**Context1:** At camp at room temperature, Priya sets an ice cube onto a steel tray.

**Context2:** At camp at room temperature, Priya sets an ice cube onto a silicone tray.

**Target1:** The cube does not keep its shape.

**Target2:** The cube does not melt right away.

Review: 14w / 14w; 7w / 7w. Matched negated-target twin of `TC06b` with zero negation words in either context.

### TC06i (skill=`conductive_cooling_and_contact_melt` | sub=`room_temp_contact_melting_of_ice` | `blocks_ice_aluminum_vs_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC06f` | parent=`TC06f`)

**Context1:** Holding ice at room temperature, the left block is aluminum and the right block is foam sponge.

**Context2:** Holding ice at room temperature, the right block is aluminum and the left block is foam sponge.

**Target1:** The right ice cube stays solid longer.

**Target2:** The left ice cube stays solid longer.

Review: 17w / 17w; 7w / 7w. Matched converse-polarity twin of `TC06f` querying the ice cube that stays solid.

### TC07a (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `tray_muffin_aluminum_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** In a cool kitchen, Maya sets a hot muffin onto a bare aluminum tray.

**Context2:** In a cool kitchen, Maya sets a hot muffin onto a bare oak wood tray.

**Target1:** The muffin cools down rapidly.

**Target2:** The muffin stays warm at first.

Review: 14w / 15w; 5w / 6w. Kitchen muffin-tray contrast between aluminum vs oak wood; parent for `TC07g`.

### TC07b (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `bowl_soup_copper_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In cool camp air, Eli ladles hot soup into an open copper bowl.

**Context2:** In cool camp air, Eli ladles hot soup into an open silicone bowl.

**Target1:** The soup loses heat rapidly.

**Target2:** The soup holds heat well.

Review: 13w / 13w; 5w / 5w. Camp soup-bowl contrast between open copper vs silicone bowl; zero context negation, parent for `TC07h`.

### TC07c (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `plate_roll_iron_vs_cardboard` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In a cool shop, a baker places a hot roll onto an iron plate.

**Context2:** In a cool shop, a baker places a hot roll onto a cardboard plate.

**Target1:** The roll turns tepid quickly.

**Target2:** The roll remains hot at first.

Review: 14w / 14w; 5w / 6w. Bakery-shop plate contrast between iron vs cardboard; parent for past-tense `TC07i`.

### TC07d (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `cup_cocoa_brass_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** By a cool field, Kate pours hot cocoa into an open brass cup.

**Context2:** By a cool field, Kate pours hot cocoa into an open hard plastic cup.

**Target1:** The cocoa grows lukewarm fast.

**Target2:** The cocoa keeps hot at first.

Review: 13w / 14w; 5w / 6w. Fieldside cocoa-cup contrast between open brass vs hard plastic cup.

### TC07e (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `mat_pie_steel_vs_felt` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** On a cool cart, a vendor rests a hot pie onto a steel mat.

**Context2:** On a cool cart, a vendor rests a hot pie onto a felt mat.

**Target1:** The pie drops warmth rapidly.

**Target2:** The pie retains warmth well.

Review: 14w / 14w; 5w / 5w. Street-cart mat contrast between steel vs felt.

### TC07f (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `mugs_tea_steel_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Filled equally with hot tea, the left open mug is steel and the right open mug is ceramic.

**Context2:** Filled equally with hot tea, the right open mug is steel and the left open mug is ceramic.

**Target1:** The left tea chills first.

**Target2:** The right tea chills first.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting open steel vs ceramic mug; parent for converse `TC07j`.

### TC07g (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `tray_muffin_aluminum_vs_oak_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC07a` | parent=`TC07a`)

**Context1:** In a cool kitchen, Maya places a hot muffin onto a bare aluminum tray.

**Context2:** In a cool kitchen, Maya places a hot muffin onto a bare oak wood tray.

**Target1:** The muffin cools down rapidly.

**Target2:** The muffin stays warm at first.

Review: 14w / 15w; 5w / 6w. Matched synonym-predicate twin of `TC07a` replacing `sets` with `places`.

### TC07h (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `bowl_soup_copper_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC07b` | parent=`TC07b`)

**Context1:** In cool camp air, Eli ladles hot soup into an open copper bowl.

**Context2:** In cool camp air, Eli ladles hot soup into an open silicone bowl.

**Target1:** The soup does not keep hot.

**Target2:** The soup does not turn tepid.

Review: 13w / 13w; 6w / 6w. Matched negated-target twin of `TC07b` with zero negation words in either context.

### TC07i (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `plate_roll_iron_vs_cardboard` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC07c` | parent=`TC07c`)

**Context1:** In a cool shop, a baker placed a hot roll onto an iron plate.

**Context2:** In a cool shop, a baker placed a hot roll onto a cardboard plate.

**Target1:** The roll turned tepid quickly.

**Target2:** The roll remained hot at first.

Review: 14w / 14w; 5w / 6w. Matched past-tense twin of `TC07c`.

### TC07j (skill=`conductive_cooling_and_contact_melt` | sub=`conductive_cooling_of_hot_food_and_drinks` | `mugs_tea_steel_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC07f` | parent=`TC07f`)

**Context1:** Filled equally with hot tea, the left open mug is steel and the right open mug is ceramic.

**Context2:** Filled equally with hot tea, the right open mug is steel and the left open mug is ceramic.

**Target1:** The right tea stays warm longer.

**Target2:** The left tea stays warm longer.

Review: 18w / 18w; 6w / 6w. Matched converse-polarity twin of `TC07f` querying the warmer mug.

### TC08a (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `ice_block_aluminum_vs_oak_wood_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** At room temperature, an ice cube placed on a flat block melts rapidly into water.

**Context2:** At room temperature, an ice cube placed on a flat block stays solid at first.

**Target1:** The block consists of aluminum.

**Target2:** The block consists of oak wood.

Review: 15w / 15w; 5w / 6w. Reverse ice-melting block diagnosis contrasting aluminum vs oak wood; parent for `TC08h`.

### TC08b (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `hall_railing_steel_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:4/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Inside a cool hallway, a railing feels sharply cold to the touch.

**Context2:** Inside a cool hallway, a railing feels mildly cool to the touch.

**Target1:** The railing uses steel.

**Target2:** The railing uses hard plastic.

Review: 12w / 12w; 4w / 5w. Reverse cool-hallway railing diagnosis contrasting steel vs hard plastic; parent for past-tense `TC08i`.

### TC08c (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `camp_mug_copper_vs_ceramic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:7/7 | tier=`simple_baseline` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** In cool camp air, hot broth inside an open mug cools down rapidly.

**Context2:** In cool camp air, hot broth inside an open mug stays hot at first.

**Target1:** The hot broth fills a copper mug.

**Target2:** The hot broth fills a ceramic mug.

Review: 13w / 14w; 7w / 7w. Reverse camp-mug cooling diagnosis contrasting copper vs ceramic.

### TC08d (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `gym_seat_conductor_vs_insulator_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** In a cool gym, a seat feels sharply cold against bare hands.

**Context2:** In a cool gym, a seat feels mildly cool against bare hands.

**Target1:** The seat conducts heat rapidly.

**Target2:** The seat resists heat flow.

Review: 12w / 12w; 5w / 5w. Reverse conductive-feel property diagnosis for an anonymous gym seat.

### TC08e (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `pie_mat_iron_vs_sponge_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/16, T:6/7 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** On a cool bench, a hot pie set on a flat mat loses heat rapidly.

**Context2:** On a cool bench, a hot pie set on a flat mat keeps hot at first.

**Target1:** The bench supports an iron mat.

**Target2:** The bench supports a foam sponge mat.

Review: 15w / 16w; 6w / 7w. Reverse cooling-mat diagnosis contrasting iron vs foam sponge.

### TC08f (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `ice_blocks_brass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Holding ice at room temperature, the left block melts ice fast and the right block keeps ice solid.

**Context2:** Holding ice at room temperature, the right block melts ice fast and the left block keeps ice solid.

**Target1:** The left block is brass.

**Target2:** The right block is brass.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) diagnosing which block is brass; parent for `TC08g`.

### TC08g (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `ice_blocks_brass_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC08f` | parent=`TC08f`)

**Context1:** Holding ice at room temperature, the right block keeps ice solid and the left block melts ice fast.

**Context2:** Holding ice at room temperature, the left block keeps ice solid and the right block melts ice fast.

**Target1:** The left block is brass.

**Target2:** The right block is brass.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `TC08f`, preserving every word while naming the slower block first.

### TC08h (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `ice_block_aluminum_vs_oak_wood_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:6/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC08a` | parent=`TC08a`)

**Context1:** At room temperature, an ice cube placed on a flat block melts rapidly into water.

**Context2:** At room temperature, an ice cube placed on a flat block stays solid at first.

**Target1:** The block is made of aluminum.

**Target2:** The block is made of oak wood.

Review: 15w / 15w; 6w / 7w. Matched target-synonym twin of `TC08a` holding contexts fixed.

### TC08i (skill=`conductive_cooling_and_contact_melt` | sub=`reverse_conductive_cooling_and_melt_diagnosis` | `hall_railing_steel_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:4/5 | control=`tense` | tense=`past` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC08b` | parent=`TC08b`)

**Context1:** Inside a cool hallway, a railing felt sharply cold to the touch.

**Context2:** Inside a cool hallway, a railing felt mildly cool to the touch.

**Target1:** The railing used steel.

**Target2:** The railing used hard plastic.

Review: 12w / 12w; 4w / 5w. Matched past-tense twin of `TC08b`.

### TC09a (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `dash_chocolate_vs_chalk` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya leaves a piece of chocolate on a hot car dash.

**Context2:** Maya leaves a piece of chalk on a hot car dash.

**Target1:** The piece melts into soft mush.

**Target2:** The piece keeps its firm shape.

Review: 11w / 11w; 6w / 6w. Hot car-dash contrast between chocolate vs chalk; parent for passive `TC09h`.

### TC09b (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `rock_crayon_vs_slate` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen sets a crayon stick on a hot sunny rock.

**Context2:** Owen sets a slate stick on a hot sunny rock.

**Target1:** The stick softens quickly.

**Target2:** The stick stays rigid.

Review: 10w / 10w; 4w / 4w. Sunny-rock contrast between crayon vs slate stick; parent for `TC09i`.

### TC09c (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `shelf_margarine_vs_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora leaves a cube of margarine on a warm stove shelf.

**Context2:** Nora leaves a cube of glass on a warm stove shelf.

**Target1:** The cube pools across the shelf.

**Target2:** The cube sits solid in place.

Review: 11w / 11w; 6w / 6w. Warm stove-shelf contrast between margarine vs glass.

### TC09d (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `bleacher_lip_balm_vs_brass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Kate sets a stick of lip balm on a hot bleacher.

**Context2:** Kate sets a stick of brass on a hot bleacher.

**Target1:** The stick liquefies into grease.

**Target2:** The stick remains hard throughout.

Review: 11w / 10w; 5w / 5w. Hot-bleacher contrast between lip balm vs brass.

### TC09e (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `heater_candle_wax_vs_granite` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A worker places a lump of candle wax beside a hot heater.

**Context2:** A worker places a lump of granite beside a hot heater.

**Target1:** The lump slumps down flat.

**Target2:** The lump holds crisp edges.

Review: 12w / 11w; 5w / 5w. Workshop-heater contrast between candle wax vs granite.

### TC09f (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `sun_dishes_butter_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Set equally in hot summer sun, the left dish holds cold butter and the right dish holds ceramic.

**Context2:** Set equally in hot summer sun, the left dish holds ceramic and the right dish holds cold butter.

**Target1:** The left item turns liquid.

**Target2:** The right item turns liquid.

Review: 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting cold butter vs ceramic; parent for `TC09g`.

### TC09g (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `sun_dishes_butter_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC09f` | parent=`TC09f`)

**Context1:** Set equally in hot summer sun, the right dish holds ceramic and the left dish holds cold butter.

**Context2:** Set equally in hot summer sun, the right dish holds cold butter and the left dish holds ceramic.

**Target1:** The left item turns liquid.

**Target2:** The right item turns liquid.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `TC09f`, preserving every word while naming the right dish first.

### TC09h (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `dash_chocolate_vs_chalk` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC09a` | parent=`TC09a`)

**Context1:** A piece of chocolate is left on a hot car dash by Maya.

**Context2:** A piece of chalk is left on a hot car dash by Maya.

**Target1:** The piece melts into soft mush.

**Target2:** The piece keeps its firm shape.

Review: 13w / 13w; 6w / 6w. Matched passive-voice twin of `TC09a`.

### TC09i (skill=`material_softening_melting_and_heat_resistance` | sub=`gentle_warmth_melting_vs_heat_stable_solids` | `rock_crayon_vs_slate` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC09b` | parent=`TC09b`)

**Context1:** Owen sets a crayon stick on a hot sunny rock.

**Context2:** Owen sets a slate stick on a hot sunny rock.

**Target1:** The stick turns limp quickly.

**Target2:** The stick remains rigid.

Review: 10w / 10w; 5w / 4w. Matched target-synonym twin of `TC09b` holding contexts fixed.

### TC10a (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `skillet_spatula_plastic_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Noah rests a thin hard plastic spatula across a hot skillet rim.

**Context2:** Noah rests a thin silicone spatula across a hot skillet rim.

**Target1:** The spatula edge warps rapidly.

**Target2:** The spatula edge stays straight.

Review: 12w / 11w; 5w / 5w. Hot skillet-rim contrast between hard plastic vs silicone; parent for `TC10g`.

### TC10b (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `tray_wrap_vs_aluminum_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Ava places a sheet of plastic wrap on a hot baking tray.

**Context2:** Ava places a sheet of aluminum foil on a hot baking tray.

**Target1:** The sheet shrivels rapidly.

**Target2:** The sheet lies flat intact.

Review: 12w / 12w; 4w / 5w. Hot baking-tray contrast between plastic wrap vs aluminum foil; zero context negation, parent for `TC10h`.

### TC10c (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `griddle_cheese_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A cook drops a piece of cheese onto a hot griddle.

**Context2:** A cook drops a piece of ceramic onto a hot griddle.

**Target1:** The piece oozes across the griddle.

**Target2:** The piece keeps its crisp edges.

Review: 11w / 11w; 6w / 6w. Hot-griddle contrast between cheese vs ceramic.

### TC10d (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `camp_plate_soft_wax_vs_iron` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Jude sets a block of soft wax on a hot camp plate.

**Context2:** Jude sets a block of iron on a hot camp plate.

**Target1:** The block melts into liquid.

**Target2:** The block remains completely rigid.

Review: 12w / 11w; 5w / 5w. Camp hot-plate contrast between soft wax vs iron.

### TC10e (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `warmer_caramel_vs_steel` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mia places a cube of caramel on a hot food warmer.

**Context2:** Mia places a cube of steel on a hot food warmer.

**Target1:** The cube slumps into goo.

**Target2:** The cube holds sharp corners.

Review: 11w / 11w; 5w / 5w. Food-warmer contrast between caramel vs steel.

### TC10f (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `hot_plate_cups_plastic_vs_glass_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Resting equally on a hot plate, the left cup is hard plastic and the right cup is glass.

**Context2:** Resting equally on a hot plate, the left cup is glass and the right cup is hard plastic.

**Target1:** The left cup deforms from heat.

**Target2:** The right cup deforms from heat.

Review: 18w / 18w; 6w / 6w. Exact word-bag object swap contrasting hard plastic vs glass cups; parent for converse `TC10i`.

### TC10g (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `skillet_spatula_plastic_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC10a` | parent=`TC10a`)

**Context1:** Noah lays a thin hard plastic spatula across a hot skillet rim.

**Context2:** Noah lays a thin silicone spatula across a hot skillet rim.

**Target1:** The spatula edge warps rapidly.

**Target2:** The spatula edge stays straight.

Review: 12w / 11w; 5w / 5w. Matched synonym-predicate twin of `TC10a` replacing `rests` with `lays`.

### TC10h (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `tray_wrap_vs_aluminum_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`TC10b` | parent=`TC10b`)

**Context1:** Ava places a sheet of plastic wrap on a hot baking tray.

**Context2:** Ava places a sheet of aluminum foil on a hot baking tray.

**Target1:** The sheet does not stay smooth.

**Target2:** The sheet does not curl up.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `TC10b` with zero negation words in either context.

### TC10i (skill=`material_softening_melting_and_heat_resistance` | sub=`hot_pan_and_oven_softening_vs_heatproof_tools` | `hot_plate_cups_plastic_vs_glass_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC10f` | parent=`TC10f`)

**Context1:** Resting equally on a hot plate, the left cup is hard plastic and the right cup is glass.

**Context2:** Resting equally on a hot plate, the left cup is glass and the right cup is hard plastic.

**Target1:** The right cup holds firm shape.

**Target2:** The left cup holds firm shape.

Review: 18w / 18w; 6w / 6w. Matched converse-polarity twin of `TC10f` querying the intact cup.

### TC11a (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `dish_candle_wax_vs_olive_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:7/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo pours melted candle wax into a cool dish.

**Context2:** Leo pours warm olive oil into a cool dish.

**Target1:** The pool hardens into a firm solid.

**Target2:** The pool stays a runny liquid.

Review: 9w / 9w; 7w / 6w. Cool-dish cooling contrast between melted candle wax vs warm olive oil; parent for `TC11g`.

### TC11b (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `tin_lip_balm_vs_water` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Priya drips melted lip balm into a cool camp tin.

**Context2:** Priya drips warm water into a cool camp tin.

**Target1:** The batch firms into a solid.

**Target2:** The batch remains a thin liquid.

Review: 10w / 9w; 6w / 6w. Camp-tin cooling contrast between melted lip balm vs warm water; zero context negation, parent for `TC11h`.

### TC11c (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `tray_soft_wax_vs_mineral_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A maker spoons melted soft wax into a cool shop tray.

**Context2:** A maker spoons warm mineral oil into a cool shop tray.

**Target1:** The pool stiffens steadily.

**Target2:** The pool flows freely inside.

Review: 11w / 11w; 4w / 5w. Shop-tray cooling contrast between melted soft wax vs warm mineral oil; parent for past-tense `TC11i`.

### TC11d (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `bowl_caramel_vs_apple_juice` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Zara ladles melted caramel into a cool bowl after practice.

**Context2:** Zara ladles warm apple juice into a cool bowl after practice.

**Target1:** The layer sets completely firm.

**Target2:** The layer swirls freely inside.

Review: 10w / 11w; 5w / 5w. Practice-bowl cooling contrast between melted caramel vs warm apple juice.

### TC11e (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `plate_cheese_vs_vinegar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A cook tips melted cheese onto a cool flat plate.

**Context2:** A cook tips warm vinegar onto a cool flat plate.

**Target1:** The puddle solidifies quickly.

**Target2:** The puddle spreads freely.

Review: 10w / 10w; 4w / 4w. Street-plate cooling contrast between melted cheese vs warm vinegar.

### TC11f (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `cups_chocolate_vs_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Cooling equally to room temperature, the left cup holds melted chocolate and the right cup holds hot water.

**Context2:** Cooling equally to room temperature, the left cup holds hot water and the right cup holds melted chocolate.

**Target1:** The left cup turns solid.

**Target2:** The right cup turns solid.

Review: 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting melted chocolate vs hot water; parent for converse `TC11j`.

### TC11g (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `dish_candle_wax_vs_olive_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:7/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC11a` | parent=`TC11a`)

**Context1:** Leo spoons melted candle wax into a cool dish.

**Context2:** Leo spoons warm olive oil into a cool dish.

**Target1:** The pool hardens into a firm solid.

**Target2:** The pool stays a runny liquid.

Review: 9w / 9w; 7w / 6w. Matched synonym-predicate twin of `TC11a` replacing `pours` with `spoons`.

### TC11h (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `tin_lip_balm_vs_water` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC11b` | parent=`TC11b`)

**Context1:** Priya drips melted lip balm into a cool camp tin.

**Context2:** Priya drips warm water into a cool camp tin.

**Target1:** The batch does not stay fluid.

**Target2:** The batch does not turn solid.

Review: 10w / 9w; 6w / 6w. Matched negated-target twin of `TC11b` with zero negation words in either context.

### TC11i (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `tray_soft_wax_vs_mineral_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC11c` | parent=`TC11c`)

**Context1:** A maker spooned melted soft wax into a cool shop tray.

**Context2:** A maker spooned warm mineral oil into a cool shop tray.

**Target1:** The pool stiffened steadily.

**Target2:** The pool flowed freely inside.

Review: 11w / 11w; 4w / 5w. Matched past-tense twin of `TC11c`.

### TC11j (skill=`material_softening_melting_and_heat_resistance` | sub=`room_temp_resolidifying_vs_staying_liquid` | `cups_chocolate_vs_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC11f` | parent=`TC11f`)

**Context1:** Cooling equally to room temperature, the left cup holds melted chocolate and the right cup holds hot water.

**Context2:** Cooling equally to room temperature, the left cup holds hot water and the right cup holds melted chocolate.

**Target1:** The right cup stays liquid.

**Target2:** The left cup stays liquid.

Review: 18w / 18w; 5w / 5w. Matched converse-polarity twin of `TC11f` querying the liquid cup.

### TC12a (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `spatula_plastic_vs_silicone_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/14, T:5/4 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Resting on a hot skillet rim, a thin spatula edge softens and bends out of shape.

**Context2:** Resting on a hot skillet rim, a thin spatula edge stays firm and straight.

**Target1:** The spatula uses hard plastic.

**Target2:** The spatula uses silicone.

Review: 16w / 14w; 5w / 4w. Reverse hot-skillet spatula diagnosis contrasting hard plastic vs silicone; parent for `TC12h`.

### TC12b (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `dash_wax_vs_chalk_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A small stick on a hot car dash melts into a greasy puddle.

**Context2:** A small stick on a hot car dash keeps its crisp solid shape.

**Target1:** The stick consists of candle wax.

**Target2:** The stick consists of chalk.

Review: 13w / 13w; 6w / 5w. Reverse car-dash stick diagnosis contrasting candle wax vs chalk; parent for past-tense `TC12i`.

### TC12c (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `camp_dish_chocolate_vs_oil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A warm liquid in a camp dish cools down and hardens solid.

**Context2:** A warm liquid in a camp dish cools down and stays runny.

**Target1:** The dish holds melted chocolate.

**Target2:** The dish holds cooking oil.

Review: 12w / 12w; 5w / 5w. Reverse cooling-dish diagnosis contrasting melted chocolate vs cooking oil.

### TC12d (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `bench_block_warmth_resistance_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:6/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** A small block left on a hot sunny bench melts into mush.

**Context2:** A small block left on a hot sunny bench stays crisp and firm.

**Target1:** The solid melts under mild warmth.

**Target2:** The solid resists mild warmth.

Review: 12w / 13w; 6w / 5w. Reverse mild-warmth heat-resistance diagnosis for an anonymous solid.

### TC12e (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `tray_wrap_vs_foil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A thin sheet placed on a hot baking tray shrivels and melts.

**Context2:** A thin sheet placed on a hot baking tray stays flat intact.

**Target1:** Plastic wrap covers the tray.

**Target2:** Aluminum foil covers the tray.

Review: 12w / 12w; 5w / 5w. Reverse baking-tray sheet diagnosis contrasting plastic wrap vs aluminum foil.

### TC12f (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `sun_pieces_butter_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sitting equally in hot summer sun, the left piece melts fast and the right piece stays hard.

**Context2:** Sitting equally in hot summer sun, the left piece stays hard and the right piece melts fast.

**Target1:** The left piece is cold butter.

**Target2:** The right piece is cold butter.

Review: 17w / 17w; 6w / 6w. Exact word-bag object swap diagnosing which piece is cold butter; parent for `TC12g`.

### TC12g (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `sun_pieces_butter_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC12f` | parent=`TC12f`)

**Context1:** Sitting equally in hot summer sun, the right piece stays hard and the left piece melts fast.

**Context2:** Sitting equally in hot summer sun, the right piece melts fast and the left piece stays hard.

**Target1:** The left piece is cold butter.

**Target2:** The right piece is cold butter.

Review: 17w / 17w; 6w / 6w. Strict mention-order twin of `TC12f`, preserving every word while naming the right piece first.

### TC12h (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `spatula_plastic_vs_silicone_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/14, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC12a` | parent=`TC12a`)

**Context1:** Resting on a hot skillet rim, a thin spatula edge softens and bends out of shape.

**Context2:** Resting on a hot skillet rim, a thin spatula edge stays firm and straight.

**Target1:** The spatula is made of hard plastic.

**Target2:** The spatula is made of silicone.

Review: 16w / 14w; 7w / 6w. Matched target-synonym twin of `TC12a` holding contexts fixed.

### TC12i (skill=`material_softening_melting_and_heat_resistance` | sub=`reverse_melting_and_heat_resistance_diagnosis` | `dash_wax_vs_chalk_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/5 | control=`tense` | tense=`past` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC12b` | parent=`TC12b`)

**Context1:** A small stick on a hot car dash melted into a greasy puddle.

**Context2:** A small stick on a hot car dash kept its crisp solid shape.

**Target1:** The stick consisted of candle wax.

**Target2:** The stick consisted of chalk.

Review: 13w / 13w; 6w / 5w. Matched past-tense twin of `TC12b`.

### TC13a (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `rods_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`TC13b`)

**Context1:** Dipped in boiling water, the left rod is thin aluminum and the right rod is thick oak wood.

**Context2:** Dipped in boiling water, the right rod is thin aluminum and the left rod is thick oak wood.

**Target1:** The left rod top warms first.

**Target2:** The right rod top warms first.

Review: 18w / 18w; 6w / 6w. Grid `TC13` aligned cell (`thin` matches faster conduction, `thick` matches slower), correct entity first; parent for `TC13g`.

### TC13b (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `rods_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`TC13a`)

**Context1:** Dipped in boiling water, the left rod is thick aluminum and the right rod is thin oak wood.

**Context2:** Dipped in boiling water, the right rod is thick aluminum and the left rod is thin oak wood.

**Target1:** The left rod top warms first.

**Target2:** The right rod top warms first.

Review: 18w / 18w; 6w / 6w. Grid `TC13` conflicting cell (`thick` conflicts with faster conduction, `thin` with slower), correct entity first; parent for `TC13h`.

### TC13c (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `soup_thick_copper_vs_thin_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen leaves a thick copper spoon inside a pot of hot camp soup.

**Context2:** Owen leaves a thin silicone spoon inside a pot of hot camp soup.

**Target1:** The spoon handle heats fast.

**Target2:** The spoon handle stays cool.

Review: 13w / 13w; 5w / 5w. Conflicting thickness cue contrasting thick copper vs thin silicone spoon; parent for passive `TC13i`.

### TC13d (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `hot_plate_thick_iron_vs_thin_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A worker sets a thick iron bar on a hot plate.

**Context2:** A worker sets a thin rubber bar on a hot plate.

**Target1:** The top end turns scorching.

**Target2:** The top end remains cool.

Review: 11w / 11w; 5w / 5w. Conflicting thickness cue contrasting thick iron vs thin rubber bar; parent for `TC13j`.

### TC13e (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `flask_thick_steel_vs_thin_felt` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mia grips a hot flask using a thick steel sleeve.

**Context2:** Mia grips a hot flask using a thin felt sleeve.

**Target1:** Her fingers feel sharp heat.

**Target2:** Her fingers keep comfortable.

Review: 10w / 10w; 5w / 4w. Conflicting thickness cue contrasting thick steel vs thin felt sleeve.

### TC13f (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `slabs_thick_brass_vs_thin_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Holding ice at room temperature, the left slab is thick brass and the right slab is thin foam sponge.

**Context2:** Holding ice at room temperature, the left slab is thin foam sponge and the right slab is thick brass.

**Target1:** The left ice cube melts first.

**Target2:** The right ice cube melts first.

Review: 19w / 19w; 6w / 6w. Exact word-bag object swap contrasting thick brass vs thin foam sponge slab.

### TC13g (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `rods_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`TC13a` | parent=`TC13a`)

**Context1:** Dipped in boiling water, the right rod is thick oak wood and the left rod is thin aluminum.

**Context2:** Dipped in boiling water, the left rod is thick oak wood and the right rod is thin aluminum.

**Target1:** The left rod top warms first.

**Target2:** The right rod top warms first.

Review: 18w / 18w; 6w / 6w. Grid `TC13` aligned cell, correct entity second.

### TC13h (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `rods_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`TC13b` | parent=`TC13b`)

**Context1:** Dipped in boiling water, the right rod is thin oak wood and the left rod is thick aluminum.

**Context2:** Dipped in boiling water, the left rod is thin oak wood and the right rod is thick aluminum.

**Target1:** The left rod top warms first.

**Target2:** The right rod top warms first.

Review: 18w / 18w; 6w / 6w. Grid `TC13` conflicting cell, correct entity second.

### TC13i (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `soup_thick_copper_vs_thin_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC13c` | parent=`TC13c`)

**Context1:** Inside a pot of hot camp soup, a thick copper spoon is left by Owen.

**Context2:** Inside a pot of hot camp soup, a thin silicone spoon is left by Owen.

**Target1:** The spoon handle heats fast.

**Target2:** The spoon handle stays cool.

Review: 15w / 15w; 5w / 5w. Matched passive-voice twin of `TC13c`.

### TC13j (skill=`thermal_material_dissociation` | sub=`thickness_vs_material_conductivity` | `hot_plate_thick_iron_vs_thin_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC13d` | parent=`TC13d`)

**Context1:** A worker places a thick iron bar on a hot plate.

**Context2:** A worker places a thin rubber bar on a hot plate.

**Target1:** The top end turns scorching.

**Target2:** The top end remains cool.

Review: 11w / 11w; 5w / 5w. Matched synonym-predicate twin of `TC13d` replacing `sets` with `places`.

### TC14a (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_aluminum_vs_mild_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Nora sets an ice cube on a room-temperature aluminum block that feels sharply cold.

**Context2:** Nora sets an ice cube on a room-temperature oak wood block that feels mildly cool.

**Target1:** The ice melts into water rapidly.

**Target2:** The ice stays solid at first.

Review: 14w / 15w; 6w / 6w. Conflicting cold-feel cue contrasting aluminum vs oak wood; parent for `TC14g`.

### TC14b (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_steel_vs_mild_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo drops an ice cube onto a room-temperature steel tray that feels icy cold.

**Context2:** Leo drops an ice cube onto a room-temperature silicone tray that feels mildly cool.

**Target1:** The cube turns to water fast.

**Target2:** The cube remains solid at first.

Review: 14w / 14w; 6w / 6w. Conflicting cold-feel cue contrasting steel vs silicone tray; zero context negation, parent for `TC14h`.

### TC14c (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_iron_vs_mild_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A worker places an ice cube on a room-temperature iron plate that feels cold.

**Context2:** A worker places an ice cube on a room-temperature rubber plate that feels mild.

**Target1:** The ice shrinks into a puddle.

**Target2:** The ice keeps a firm edge.

Review: 14w / 14w; 6w / 6w. Conflicting cold-feel cue contrasting iron vs rubber plate; parent for past-tense `TC14j`.

### TC14d (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_brass_vs_mild_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Zara lays an ice cube on a room-temperature brass bar that feels sharply cold.

**Context2:** Zara lays an ice cube on a room-temperature hard plastic bar that feels mild.

**Target1:** The cube softens into water fast.

**Target2:** The cube holds firm at first.

Review: 14w / 14w; 6w / 6w. Conflicting cold-feel cue contrasting brass vs hard plastic bar.

### TC14e (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_copper_vs_mild_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Jude rests an ice cube on a room-temperature copper dish that feels cold.

**Context2:** Jude rests an ice cube on a room-temperature ceramic dish that feels mild.

**Target1:** The cube pools across the dish.

**Target2:** The cube sits intact at first.

Review: 13w / 13w; 6w / 6w. Conflicting cold-feel cue contrasting copper vs ceramic dish.

### TC14f (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `slabs_cold_copper_vs_mild_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Holding ice at room temperature, the left slab is cold-feeling copper and the right slab is mild foam sponge.

**Context2:** Holding ice at room temperature, the left slab is mild foam sponge and the right slab is cold-feeling copper.

**Target1:** The left ice cube thaws first.

**Target2:** The right ice cube thaws first.

Review: 19w / 19w; 6w / 6w. Exact word-bag object swap contrasting cold-feeling copper vs mild foam sponge slab; parent for converse `TC14i`.

### TC14g (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_aluminum_vs_mild_wood` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC14a` | parent=`TC14a`)

**Context1:** Nora sets an ice cube on a room-temperature aluminum block that feels sharply cold.

**Context2:** Nora sets an ice cube on a room-temperature oak wood block that feels mildly cool.

**Target1:** The ice turns liquid fast.

**Target2:** The ice remains hard at first.

Review: 14w / 15w; 5w / 6w. Matched target-synonym twin of `TC14a` holding contexts fixed.

### TC14h (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_steel_vs_mild_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC14b` | parent=`TC14b`)

**Context1:** Leo drops an ice cube onto a room-temperature steel tray that feels icy cold.

**Context2:** Leo drops an ice cube onto a room-temperature silicone tray that feels mildly cool.

**Target1:** The cube does not stay solid.

**Target2:** The cube does not melt fast.

Review: 14w / 14w; 6w / 6w. Matched negated-target twin of `TC14b` with zero negation words in either context.

### TC14i (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `slabs_cold_copper_vs_mild_sponge_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC14f` | parent=`TC14f`)

**Context1:** Holding ice at room temperature, the left slab is cold-feeling copper and the right slab is mild foam sponge.

**Context2:** Holding ice at room temperature, the left slab is mild foam sponge and the right slab is cold-feeling copper.

**Target1:** The right ice cube stays solid longer.

**Target2:** The left ice cube stays solid longer.

Review: 19w / 19w; 7w / 7w. Matched converse-polarity twin of `TC14f` querying the slower ice cube.

### TC14j (skill=`thermal_material_dissociation` | sub=`cold_feel_metal_vs_fast_ice_melting` | `ice_cold_iron_vs_mild_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC14c` | parent=`TC14c`)

**Context1:** A worker placed an ice cube on a room-temperature iron plate that felt cold.

**Context2:** A worker placed an ice cube on a room-temperature rubber plate that felt mild.

**Target1:** The ice shrank into a puddle.

**Target2:** The ice kept a firm edge.

Review: 14w / 14w; 6w / 6w. Matched past-tense twin of `TC14c`.

### TC15a (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `spatula_stiff_plastic_vs_bendable_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Noah rests a stiff hard plastic spatula on a hot skillet rim.

**Context2:** Noah rests a bendable silicone spatula on a hot skillet rim.

**Target1:** The spatula edge warps rapidly.

**Target2:** The spatula edge stays straight.

Review: 12w / 11w; 5w / 5w. Conflicting stiffness cue contrasting stiff hard plastic vs bendable silicone; parent for `TC15g`.

### TC15b (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `plate_firm_wax_vs_flexible_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Maya places a firm strip of candle wax on a hot camp plate.

**Context2:** Maya places a flexible strip of silicone on a hot camp plate.

**Target1:** The strip melts into liquid.

**Target2:** The strip keeps its shape.

Review: 13w / 12w; 5w / 5w. Conflicting firmness cue contrasting firm candle wax vs flexible silicone; zero context negation, parent for `TC15h`.

### TC15c (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `tray_stiff_plastic_vs_flexible_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A baker places a stiff sheet of hard plastic on a hot tray.

**Context2:** A baker places a flexible sheet of aluminum foil on a hot tray.

**Target1:** The sheet softens and bends.

**Target2:** The sheet remains completely flat.

Review: 13w / 13w; 5w / 5w. Conflicting stiffness cue contrasting stiff hard plastic vs flexible aluminum foil; parent for past-tense `TC15i`.

### TC15d (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `bench_hard_chocolate_vs_soft_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Kate sets a hard piece of chocolate on a hot sunny bench.

**Context2:** Kate sets a soft piece of silicone on a hot sunny bench.

**Target1:** The piece turns into mush.

**Target2:** The piece holds firm form.

Review: 12w / 12w; 5w / 5w. Conflicting hardness cue contrasting hard chocolate vs soft silicone.

### TC15e (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `griddle_firm_caramel_vs_soft_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A cook drops a firm cube of caramel onto a hot griddle.

**Context2:** A cook drops a soft cube of silicone onto a hot griddle.

**Target1:** The cube slumps into goo.

**Target2:** The cube sits intact throughout.

Review: 12w / 12w; 5w / 5w. Conflicting firmness cue contrasting firm caramel vs soft silicone.

### TC15f (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `tray_stiff_crayon_vs_flexible_silicone_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Sitting equally on a hot tray, the left piece is stiff crayon and the right piece is flexible silicone.

**Context2:** Sitting equally on a hot tray, the left piece is flexible silicone and the right piece is stiff crayon.

**Target1:** The left piece liquefies fast.

**Target2:** The right piece liquefies fast.

Review: 19w / 19w; 5w / 5w. Exact word-bag object swap contrasting stiff crayon vs flexible silicone.

### TC15g (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `spatula_stiff_plastic_vs_bendable_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC15a` | parent=`TC15a`)

**Context1:** Noah lays a stiff hard plastic spatula on a hot skillet rim.

**Context2:** Noah lays a bendable silicone spatula on a hot skillet rim.

**Target1:** The spatula edge warps rapidly.

**Target2:** The spatula edge stays straight.

Review: 12w / 11w; 5w / 5w. Matched synonym-predicate twin of `TC15a` replacing `rests` with `lays`.

### TC15h (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `plate_firm_wax_vs_flexible_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`TC15b` | parent=`TC15b`)

**Context1:** Maya places a firm strip of candle wax on a hot camp plate.

**Context2:** Maya places a flexible strip of silicone on a hot camp plate.

**Target1:** The strip does not stay firm.

**Target2:** The strip does not turn liquid.

Review: 13w / 12w; 6w / 6w. Matched negated-target twin of `TC15b` with zero negation words in either context.

### TC15i (skill=`thermal_material_dissociation` | sub=`rigid_hard_vs_flexible_heat_resistance` | `tray_stiff_plastic_vs_flexible_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`TC15c` | parent=`TC15c`)

**Context1:** A baker placed a stiff sheet of hard plastic on a hot tray.

**Context2:** A baker placed a flexible sheet of aluminum foil on a hot tray.

**Target1:** The sheet softened and bent.

**Target2:** The sheet remained completely flat.

Review: 13w / 13w; 5w / 5w. Matched past-tense twin of `TC15c`.

### TC16a (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`TC16b`)

**Context1:** Steeping equally in hot soup, the left spoon is shiny steel and the right spoon is dull oak wood.

**Context2:** Steeping equally in hot soup, the right spoon is shiny steel and the left spoon is dull oak wood.

**Target1:** The left spoon handle heats first.

**Target2:** The right spoon handle heats first.

Review: 19w / 19w; 6w / 6w. Grid `TC16` aligned cell (`shiny` paired with metal conduction, `dull` with wood insulation), correct entity first; parent for `TC16g`.

### TC16b (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`TC16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`TC16a`)

**Context1:** Steeping equally in hot soup, the left spoon is dull steel and the right spoon is shiny oak wood.

**Context2:** Steeping equally in hot soup, the right spoon is dull steel and the left spoon is shiny oak wood.

**Target1:** The left spoon handle heats first.

**Target2:** The right spoon handle heats first.

Review: 19w / 19w; 6w / 6w. Grid `TC16` conflicting cell (`dull` paired with metal conduction, `shiny` with wood insulation), correct entity first; parent for `TC16h`.

### TC16c (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `bar_dull_copper_vs_shiny_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Eli dips one end of a dull copper bar into boiling water.

**Context2:** Eli dips one end of a shiny glass bar into boiling water.

**Target1:** The dry end warms rapidly.

**Target2:** The dry end stays cool.

Review: 12w / 12w; 5w / 5w. Conflicting shine cue contrasting dull copper vs shiny glass bar; parent for `TC16i`.

### TC16d (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `ice_dull_aluminum_vs_shiny_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Priya sets an ice cube onto a dull aluminum plate at room temperature.

**Context2:** Priya sets an ice cube onto a shiny ceramic plate at room temperature.

**Target1:** The ice melts into water.

**Target2:** The ice remains solid at first.

Review: 13w / 13w; 5w / 6w. Conflicting shine cue contrasting dull aluminum vs shiny ceramic plate.

### TC16e (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `tool_dull_iron_vs_shiny_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A mechanic grips a dull iron tool in a cool shop.

**Context2:** A mechanic grips a shiny hard plastic tool in a cool shop.

**Target1:** His hand turns sharply cold.

**Target2:** His hand keeps fairly warm.

Review: 11w / 12w; 5w / 5w. Conflicting shine cue contrasting dull iron vs shiny hard plastic tool.

### TC16f (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `cups_dull_brass_vs_shiny_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Filled equally with hot cocoa, the left open cup is dull brass and the right open cup is shiny ceramic.

**Context2:** Filled equally with hot cocoa, the left open cup is shiny ceramic and the right open cup is dull brass.

**Target1:** The left cocoa cools first.

**Target2:** The right cocoa cools first.

Review: 20w / 20w; 5w / 5w. Exact word-bag object swap contrasting dull brass vs shiny ceramic open cup; parent for converse `TC16j`.

### TC16g (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | supplement=`grid` | grid=`TC16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`TC16a` | parent=`TC16a`)

**Context1:** Steeping equally in hot soup, the right spoon is dull oak wood and the left spoon is shiny steel.

**Context2:** Steeping equally in hot soup, the left spoon is dull oak wood and the right spoon is shiny steel.

**Target1:** The left spoon handle heats first.

**Target2:** The right spoon handle heats first.

Review: 19w / 19w; 6w / 6w. Grid `TC16` aligned cell, correct entity second.

### TC16h (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `spoons_shine_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | supplement=`grid` | grid=`TC16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`TC16b` | parent=`TC16b`)

**Context1:** Steeping equally in hot soup, the right spoon is shiny oak wood and the left spoon is dull steel.

**Context2:** Steeping equally in hot soup, the left spoon is shiny oak wood and the right spoon is dull steel.

**Target1:** The left spoon handle heats first.

**Target2:** The right spoon handle heats first.

Review: 19w / 19w; 6w / 6w. Grid `TC16` conflicting cell, correct entity second.

### TC16i (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `bar_dull_copper_vs_shiny_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC16c` | parent=`TC16c`)

**Context1:** Eli dips one end of a dull copper bar into boiling water.

**Context2:** Eli dips one end of a shiny glass bar into boiling water.

**Target1:** The dry end grows hot fast.

**Target2:** The dry end keeps cool.

Review: 12w / 12w; 6w / 5w. Matched target-synonym twin of `TC16c` holding contexts fixed.

### TC16j (skill=`thermal_material_dissociation` | sub=`glossy_shine_vs_true_thermal_conduction` | `cups_dull_brass_vs_shiny_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`TC16f` | parent=`TC16f`)

**Context1:** Filled equally with hot cocoa, the left open cup is dull brass and the right open cup is shiny ceramic.

**Context2:** Filled equally with hot cocoa, the left open cup is shiny ceramic and the right open cup is dull brass.

**Target1:** The right cocoa stays hot longer.

**Target2:** The left cocoa stays hot longer.

Review: 20w / 20w; 6w / 6w. Matched converse-polarity twin of `TC16f` querying the hotter cup.

## Family: `drying_curing_and_environmental_aging` (112 scenes, 166 pairs)

### DC01a (skill=`drying_curing_and_hardening` | sub=`open_air_drying_vs_sealed_staying_soft` | `tub_play_dough_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Maya leaves a tub of play dough open on a shelf all afternoon.

**Context2:** Maya leaves a tub of play dough sealed on a shelf all afternoon.

**Target1:** The dough dries hard and brittle.

**Target2:** The dough stays soft and pliable.

Review: 13w / 13w; 6w / 6w. Household shelf contrast between open vs sealed play dough all afternoon; parent for passive `DC01h`.

### DC01b (skill=`drying_curing_and_hardening` | sub=`open_air_drying_vs_sealed_staying_soft` | `rack_bread_uncovered_vs_bagged` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A baker leaves a loaf of fresh bread uncovered on a rack for days.

**Context2:** A baker leaves a loaf of fresh bread sealed inside a bag for days.

**Target1:** The loaf turns stale and hard.

**Target2:** The loaf remains soft and fresh.

Review: 14w / 14w; 6w / 6w. Bakery-rack contrast between uncovered vs sealed fresh bread over days; parent for `DC01i`.

### DC01c (skill=`drying_curing_and_hardening` | sub=`open_air_drying_vs_sealed_staying_soft` | `bottle_glue_uncapped_vs_capped` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A carpenter leaves a bottle of white glue uncapped on a bench for hours.

**Context2:** A carpenter leaves a bottle of white glue capped on a bench for hours.

**Target1:** The glue clogs at the tip.

**Target2:** The glue flows out smoothly.

Review: 14w / 14w; 6w / 5w. Bench-bottle contrast between uncapped vs capped white glue for hours.

### DC01d (skill=`drying_curing_and_hardening` | sub=`open_air_drying_vs_sealed_staying_soft` | `jar_mud_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** At camp, Leo leaves a jar of mud open in dry wind for days.

**Context2:** At camp, Leo leaves a jar of mud sealed in dry wind for days.

**Target1:** The mud cracks into hard clods.

**Target2:** The mud keeps soft and damp.

Review: 14w / 14w; 6w / 6w. Camp-wind jar contrast between open vs sealed mud over days.

### DC01e (skill=`drying_curing_and_hardening` | sub=`open_air_drying_vs_sealed_staying_soft` | `bowl_frosting_uncovered_vs_covered` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Kate leaves a bowl of frosting uncovered on a table all afternoon.

**Context2:** Kate leaves a bowl of frosting covered airtight on a table all afternoon.

**Target1:** The frosting forms a stiff crust.

**Target2:** The frosting holds a smooth sheen.

Review: 12w / 13w; 6w / 6w. Table-bowl contrast between uncovered vs airtight frosting all afternoon.

### DC01f (skill=`drying_curing_and_hardening` | sub=`open_air_drying_vs_sealed_staying_soft` | `cans_wet_paint_open_vs_sealed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Left for days, the left can of wet paint sits open and the right can sits sealed.

**Context2:** Left for days, the left can of wet paint sits sealed and the right can sits open.

**Target1:** The left paint crusts over.

**Target2:** The right paint crusts over.

Review: 17w / 17w; 5w / 5w. Exact word-bag object swap contrasting open vs sealed wet paint cans; parent for `DC01g`.

### DC01g (skill=`drying_curing_and_hardening` | sub=`open_air_drying_vs_sealed_staying_soft` | `cans_wet_paint_open_vs_sealed_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`DC01f` | parent=`DC01f`)

**Context1:** Left for days, the right can sits sealed and the left can of wet paint sits open.

**Context2:** Left for days, the right can sits open and the left can of wet paint sits sealed.

**Target1:** The left paint crusts over.

**Target2:** The right paint crusts over.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `DC01f`, preserving every word while naming the right can first.

### DC01h (skill=`drying_curing_and_hardening` | sub=`open_air_drying_vs_sealed_staying_soft` | `tub_play_dough_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DC01a` | parent=`DC01a`)

**Context1:** A tub of play dough is left open on a shelf all afternoon by Maya.

**Context2:** A tub of play dough is left sealed on a shelf all afternoon by Maya.

**Target1:** The dough dries hard and brittle.

**Target2:** The dough stays soft and pliable.

Review: 15w / 15w; 6w / 6w. Matched passive-voice twin of `DC01a`.

### DC01i (skill=`drying_curing_and_hardening` | sub=`open_air_drying_vs_sealed_staying_soft` | `rack_bread_uncovered_vs_bagged` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DC01b` | parent=`DC01b`)

**Context1:** A baker leaves a loaf of fresh bread uncovered on a rack for days.

**Context2:** A baker leaves a loaf of fresh bread sealed inside a bag for days.

**Target1:** The loaf grows stale and crusty.

**Target2:** The loaf stays soft inside.

Review: 14w / 14w; 6w / 5w. Matched target-synonym twin of `DC01b` holding contexts fixed.

### DC02a (skill=`drying_curing_and_hardening` | sub=`air_drying_materials_vs_non_drying_oils` | `board_paint_vs_mineral_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Leo brushes a thin coat of wet paint onto a board for hours.

**Context2:** Leo brushes a thin coat of mineral oil onto a board for hours.

**Target1:** The coat dries into a firm film.

**Target2:** The coat stays a slick grease.

Review: 13w / 13w; 7w / 6w. Workshop-board contrast between wet paint vs mineral oil for hours; parent for `DC02g`.

### DC02b (skill=`drying_curing_and_hardening` | sub=`air_drying_materials_vs_non_drying_oils` | `card_glue_vs_olive_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora spreads a thin streak of white glue on a card for an hour.

**Context2:** Nora spreads a thin streak of olive oil on a card for an hour.

**Target1:** The streak hardens completely dry.

**Target2:** The streak remains oily and wet.

Review: 14w / 14w; 5w / 6w. Household card contrast between white glue vs olive oil for an hour; zero context negation, parent for `DC02h`.

### DC02c (skill=`drying_curing_and_hardening` | sub=`air_drying_materials_vs_non_drying_oils` | `rock_mud_vs_cooking_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/16, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen smears a thin patch of mud on a rock in dry sun for hours.

**Context2:** Owen smears a thin patch of cooking oil on a rock in dry sun for hours.

**Target1:** The patch bakes into dry crust.

**Target2:** The patch keeps wet and shiny.

Review: 15w / 16w; 6w / 6w. Sunny-rock contrast between mud vs cooking oil for hours.

### DC02d (skill=`drying_curing_and_hardening` | sub=`air_drying_materials_vs_non_drying_oils` | `rail_caulk_vs_motor_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mia squeezes a strip of caulk onto a bench rail for a full day.

**Context2:** Mia squeezes a strip of motor oil onto a bench rail for a full day.

**Target1:** The strip cures firm and solid.

**Target2:** The strip smears wet on touch.

Review: 14w / 15w; 6w / 6w. Bench-rail contrast between caulk vs motor oil for a full day.

### DC02e (skill=`drying_curing_and_hardening` | sub=`air_drying_materials_vs_non_drying_oils` | `counter_frosting_vs_peanut_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A cook dabs a smear of frosting onto a counter for hours.

**Context2:** A cook dabs a smear of peanut oil onto a counter for hours.

**Target1:** The smear stiffens into crisp icing.

**Target2:** The smear pools slick and oily.

Review: 12w / 13w; 6w / 6w. Stand-counter contrast between frosting vs peanut oil for hours.

### DC02f (skill=`drying_curing_and_hardening` | sub=`air_drying_materials_vs_non_drying_oils` | `tray_drops_polish_vs_baby_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Resting uncovered for minutes on a tray, the left drop is nail polish and the right drop is baby oil.

**Context2:** Resting uncovered for minutes on a tray, the left drop is baby oil and the right drop is nail polish.

**Target1:** The left drop sets solid.

**Target2:** The right drop sets solid.

Review: 20w / 20w; 5w / 5w. Exact word-bag object swap contrasting nail polish vs baby oil; parent for converse `DC02i`.

### DC02g (skill=`drying_curing_and_hardening` | sub=`air_drying_materials_vs_non_drying_oils` | `board_paint_vs_mineral_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:7/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`DC02a` | parent=`DC02a`)

**Context1:** Leo spreads a thin coat of wet paint onto a board for hours.

**Context2:** Leo spreads a thin coat of mineral oil onto a board for hours.

**Target1:** The coat dries into a firm film.

**Target2:** The coat stays a slick grease.

Review: 13w / 13w; 7w / 6w. Matched synonym-predicate twin of `DC02a` replacing `brushes` with `spreads`.

### DC02h (skill=`drying_curing_and_hardening` | sub=`air_drying_materials_vs_non_drying_oils` | `card_glue_vs_olive_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC02b` | parent=`DC02b`)

**Context1:** Nora spreads a thin streak of white glue on a card for an hour.

**Context2:** Nora spreads a thin streak of olive oil on a card for an hour.

**Target1:** The streak does not stay wet.

**Target2:** The streak does not dry hard.

Review: 14w / 14w; 6w / 6w. Matched negated-target twin of `DC02b` with zero negation words in either context.

### DC02i (skill=`drying_curing_and_hardening` | sub=`air_drying_materials_vs_non_drying_oils` | `tray_drops_polish_vs_baby_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC02f` | parent=`DC02f`)

**Context1:** Resting uncovered for minutes on a tray, the left drop is nail polish and the right drop is baby oil.

**Context2:** Resting uncovered for minutes on a tray, the left drop is baby oil and the right drop is nail polish.

**Target1:** The right drop stays liquid.

**Target2:** The left drop stays liquid.

Review: 20w / 20w; 5w / 5w. Matched converse-polarity twin of `DC02f` querying the liquid drop.

### DC03a (skill=`drying_curing_and_hardening` | sub=`cured_waterproof_solids_vs_rewettable_dried_pastes` | `rinse_nail_polish_vs_frosting` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Nora rinses a dried coat of nail polish under warm water.

**Context2:** Nora rinses a dried coat of frosting under warm water.

**Target1:** The coat stays hard and intact.

**Target2:** The coat turns soft and runny.

Review: 11w / 10w; 6w / 6w. Warm-water rinse contrast between dried nail polish vs dried frosting; parent for `DC03g`.

### DC03b (skill=`drying_curing_and_hardening` | sub=`cured_waterproof_solids_vs_rewettable_dried_pastes` | `rain_caulk_vs_mud` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Steady rain soaks a cured bead of caulk on a porch step.

**Context2:** Steady rain soaks a dried lump of mud on a porch step.

**Target1:** The surface holds firm throughout.

**Target2:** The surface breaks down to mush.

Review: 12w / 12w; 5w / 6w. Rainwater contrast between cured caulk vs dried mud; zero context negation, parent for `DC03h`.

### DC03c (skill=`drying_curing_and_hardening` | sub=`cured_waterproof_solids_vs_rewettable_dried_pastes` | `tub_concrete_vs_clay` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** A worker submerges a cured block of concrete in a tub of water.

**Context2:** A worker submerges a dried block of unglazed clay in a tub of water.

**Target1:** The block remains completely rigid.

**Target2:** The block softens into paste.

Review: 13w / 14w; 5w / 5w. Water-tub contrast between cured concrete vs dried unglazed clay; parent for past-tense `DC03i`.

### DC03d (skill=`drying_curing_and_hardening` | sub=`cured_waterproof_solids_vs_rewettable_dried_pastes` | `sign_paint_vs_play_dough` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Zara splashes water over a dried coat of wet paint on a sign.

**Context2:** Zara splashes water over a dried lump of play dough on a sign.

**Target1:** The layer keeps a crisp finish.

**Target2:** The layer forms a slimy paste.

Review: 13w / 13w; 6w / 6w. Sign-splash contrast between dried wet paint vs dried play dough.

### DC03e (skill=`drying_curing_and_hardening` | sub=`cured_waterproof_solids_vs_rewettable_dried_pastes` | `hose_plaster_vs_mud` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A wash hose sprays a cured chunk of dry plaster on a curb.

**Context2:** A wash hose sprays a dried chunk of mud on a curb.

**Target1:** The chunk resists the spray intact.

**Target2:** The chunk washes away muddy.

Review: 13w / 12w; 6w / 5w. Curb-hose contrast between cured dry plaster vs dried mud.

### DC03f (skill=`drying_curing_and_hardening` | sub=`cured_waterproof_solids_vs_rewettable_dried_pastes` | `lumps_caulk_vs_play_dough_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | tier=`binding_control` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Soaking equally in rainwater, the left dry lump is cured caulk and the right dry lump is dried play dough.

**Context2:** Soaking equally in rainwater, the left dry lump is dried play dough and the right dry lump is cured caulk.

**Target1:** The left lump endures intact.

**Target2:** The right lump endures intact.

Review: 20w / 20w; 5w / 5w. Exact word-bag object swap contrasting cured caulk vs dried play dough; parent for converse `DC03j`.

### DC03g (skill=`drying_curing_and_hardening` | sub=`cured_waterproof_solids_vs_rewettable_dried_pastes` | `rinse_nail_polish_vs_frosting` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DC03a` | parent=`DC03a`)

**Context1:** Nora washes a dried coat of nail polish under warm water.

**Context2:** Nora washes a dried coat of frosting under warm water.

**Target1:** The coat stays hard and intact.

**Target2:** The coat turns soft and runny.

Review: 11w / 10w; 6w / 6w. Matched synonym-predicate twin of `DC03a` replacing `rinses` with `washes`.

### DC03h (skill=`drying_curing_and_hardening` | sub=`cured_waterproof_solids_vs_rewettable_dried_pastes` | `rain_caulk_vs_mud` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DC03b` | parent=`DC03b`)

**Context1:** Steady rain soaks a cured bead of caulk on a porch step.

**Context2:** Steady rain soaks a dried lump of mud on a porch step.

**Target1:** The surface does not soften.

**Target2:** The surface does not hold firm.

Review: 12w / 12w; 5w / 6w. Matched negated-target twin of `DC03b` with zero negation words in either context.

### DC03i (skill=`drying_curing_and_hardening` | sub=`cured_waterproof_solids_vs_rewettable_dried_pastes` | `tub_concrete_vs_clay` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`DC03c` | parent=`DC03c`)

**Context1:** A worker submerged a cured block of concrete in a tub of water.

**Context2:** A worker submerged a dried block of unglazed clay in a tub of water.

**Target1:** The block remained completely rigid.

**Target2:** The block softened into paste.

Review: 13w / 14w; 5w / 5w. Matched past-tense twin of `DC03c`.

### DC03j (skill=`drying_curing_and_hardening` | sub=`cured_waterproof_solids_vs_rewettable_dried_pastes` | `lumps_caulk_vs_play_dough_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DC03f` | parent=`DC03f`)

**Context1:** Soaking equally in rainwater, the left dry lump is cured caulk and the right dry lump is dried play dough.

**Context2:** Soaking equally in rainwater, the left dry lump is dried play dough and the right dry lump is cured caulk.

**Target1:** The right lump softens fast.

**Target2:** The left lump softens fast.

Review: 20w / 20w; 5w / 5w. Matched converse-polarity twin of `DC03f` querying the softening lump.

### DC04a (skill=`drying_curing_and_hardening` | sub=`reverse_drying_and_curing_diagnosis` | `play_dough_open_vs_sealed_reverse` | design=`outcome_swap__enclosure_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Left all afternoon in a tub, play dough turns hard and cracked.

**Context2:** Left all afternoon in a tub, play dough stays soft and pliable.

**Target1:** The tub sat open all afternoon.

**Target2:** The tub stayed sealed all afternoon.

Review: 12w / 12w; 6w / 6w. Reverse tub-storage diagnosis from play dough hardness; parent for `DC04h`.

### DC04b (skill=`drying_curing_and_hardening` | sub=`reverse_drying_and_curing_diagnosis` | `coat_glue_vs_mineral_oil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Brushed on a board for hours, a clear coat dries into a firm film.

**Context2:** Brushed on a board for hours, a clear coat stays wet and slick.

**Target1:** The brush uses white glue.

**Target2:** The brush uses mineral oil.

Review: 14w / 13w; 5w / 5w. Reverse drying-coat diagnosis contrasting white glue vs mineral oil; parent for past-tense `DC04i`.

### DC04c (skill=`drying_curing_and_hardening` | sub=`reverse_drying_and_curing_diagnosis` | `step_caulk_vs_mud_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/14, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Soaked by rain on a step, a dry lump holds firm intact.

**Context2:** Soaked by rain on a step, a dry lump turns back into soft mush.

**Target1:** The step carries cured caulk.

**Target2:** The step carries dried mud.

Review: 12w / 14w; 5w / 5w. Reverse rainwater-lump diagnosis contrasting cured caulk vs dried mud.

### DC04d (skill=`drying_curing_and_hardening` | sub=`reverse_drying_and_curing_diagnosis` | `smear_curing_vs_nondrying_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:6/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Left uncovered on a table for hours, a thin smear hardens completely dry.

**Context2:** Left uncovered on a table for hours, a thin smear remains slick and oily.

**Target1:** The coating hardens in open air.

**Target2:** The coating resists hardening.

Review: 13w / 14w; 6w / 4w. Reverse curing-property diagnosis for an anonymous coating.

### DC04e (skill=`drying_curing_and_hardening` | sub=`reverse_drying_and_curing_diagnosis` | `bread_open_vs_wrapped_reverse` | design=`outcome_swap__enclosure_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/14, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Left on a rack for days, a loaf of fresh bread turns hard and crusty.

**Context2:** Left on a rack for days, a loaf of fresh bread keeps soft inside.

**Target1:** The loaf faces dry open air.

**Target2:** The loaf rests inside tight wrap.

Review: 15w / 14w; 6w / 6w. Reverse bread-storage diagnosis from stale crust vs soft crumb.

### DC04f (skill=`drying_curing_and_hardening` | sub=`reverse_drying_and_curing_diagnosis` | `coats_nail_polish_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Rinsed equally under warm water, the left dried coat stays hard and the right dried coat turns runny.

**Context2:** Rinsed equally under warm water, the left dried coat turns runny and the right dried coat stays hard.

**Target1:** The left coat is nail polish.

**Target2:** The right coat is nail polish.

Review: 18w / 18w; 6w / 6w. Exact word-bag object swap diagnosing which coat is nail polish; parent for `DC04g`.

### DC04g (skill=`drying_curing_and_hardening` | sub=`reverse_drying_and_curing_diagnosis` | `coats_nail_polish_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DC04f` | parent=`DC04f`)

**Context1:** Rinsed equally under warm water, the right dried coat turns runny and the left dried coat stays hard.

**Context2:** Rinsed equally under warm water, the right dried coat stays hard and the left dried coat turns runny.

**Target1:** The left coat is nail polish.

**Target2:** The right coat is nail polish.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `DC04f`, preserving every word while naming the runny coat first.

### DC04h (skill=`drying_curing_and_hardening` | sub=`reverse_drying_and_curing_diagnosis` | `play_dough_open_vs_sealed_reverse` | design=`outcome_swap__enclosure_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DC04a` | parent=`DC04a`)

**Context1:** Left all afternoon in a tub, play dough turns hard and cracked.

**Context2:** Left all afternoon in a tub, play dough stays soft and pliable.

**Target1:** The tub remained uncovered all afternoon.

**Target2:** The tub kept shut all afternoon.

Review: 12w / 12w; 6w / 6w. Matched target-synonym twin of `DC04a` holding contexts fixed.

### DC04i (skill=`drying_curing_and_hardening` | sub=`reverse_drying_and_curing_diagnosis` | `coat_glue_vs_mineral_oil_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC04b` | parent=`DC04b`)

**Context1:** Brushed on a board for hours, a clear coat dried into a firm film.

**Context2:** Brushed on a board for hours, a clear coat stayed wet and slick.

**Target1:** The brush used white glue.

**Target2:** The brush used mineral oil.

Review: 14w / 13w; 5w / 5w. Matched past-tense twin of `DC04b`.

### DC05a (skill=`rusting_and_moisture_corrosion` | sub=`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_bolt_steel_vs_aluminum` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Maya leaves a steel bolt outside in steady rain for weeks.

**Context2:** Maya leaves an aluminum bolt outside in steady rain for weeks.

**Target1:** The bolt forms flaky orange rust.

**Target2:** The bolt stays free of rust.

Review: 11w / 11w; 6w / 6w. Outdoor rain contrast between steel vs aluminum bolt; parent for passive `DC05h`.

### DC05b (skill=`rusting_and_moisture_corrosion` | sub=`metal_corrosion_and_tarnish_vs_inert_solids` | `mist_plate_copper_vs_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Owen leaves a bright copper plate in coastal mist for months.

**Context2:** Owen leaves a glass plate in coastal mist for months.

**Target1:** The plate develops dull green patina.

**Target2:** The plate keeps its bright finish.

Review: 11w / 10w; 6w / 6w. Coastal-mist contrast between copper vs glass plate; parent for `DC05i`.

### DC05c (skill=`rusting_and_moisture_corrosion` | sub=`metal_corrosion_and_tarnish_vs_inert_solids` | `air_chain_iron_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A worker leaves a bare iron chain in damp air for days.

**Context2:** A worker leaves a hard plastic chain in damp air for days.

**Target1:** The chain builds rough orange rust.

**Target2:** The chain remains completely smooth.

Review: 12w / 12w; 6w / 5w. Damp-air contrast between bare iron vs hard plastic chain.

### DC05d (skill=`rusting_and_moisture_corrosion` | sub=`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_whistle_brass_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mia leaves a bright brass whistle in rainy weather for weeks.

**Context2:** Mia leaves a silicone whistle in rainy weather for weeks.

**Target1:** The whistle darkens with tarnish.

**Target2:** The whistle holds its clean look.

Review: 11w / 10w; 5w / 6w. Rainy-weather contrast between brass vs silicone whistle.

### DC05e (skill=`rusting_and_moisture_corrosion` | sub=`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_ring_iron_vs_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A vendor leaves a bare iron ring in steady rain for weeks.

**Context2:** A vendor leaves a rubber ring in steady rain for weeks.

**Target1:** The ring crusts with brown rust.

**Target2:** The ring sits smooth and clean.

Review: 12w / 11w; 6w / 6w. Street-rain contrast between bare iron vs rubber ring.

### DC05f (skill=`rusting_and_moisture_corrosion` | sub=`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_bolts_iron_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Soaked equally by rain for weeks, the left bolt is bare iron and the right bolt is ceramic.

**Context2:** Soaked equally by rain for weeks, the left bolt is ceramic and the right bolt is bare iron.

**Target1:** The left bolt turns rusty.

**Target2:** The right bolt turns rusty.

Review: 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting bare iron vs ceramic bolt; parent for `DC05g`.

### DC05g (skill=`rusting_and_moisture_corrosion` | sub=`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_bolts_iron_vs_ceramic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC05f` | parent=`DC05f`)

**Context1:** Soaked equally by rain for weeks, the right bolt is ceramic and the left bolt is bare iron.

**Context2:** Soaked equally by rain for weeks, the right bolt is bare iron and the left bolt is ceramic.

**Target1:** The left bolt turns rusty.

**Target2:** The right bolt turns rusty.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `DC05f`, preserving every word while naming ceramic first.

### DC05h (skill=`rusting_and_moisture_corrosion` | sub=`metal_corrosion_and_tarnish_vs_inert_solids` | `rain_bolt_steel_vs_aluminum` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC05a` | parent=`DC05a`)

**Context1:** A steel bolt is left outside in steady rain for weeks by Maya.

**Context2:** An aluminum bolt is left outside in steady rain for weeks by Maya.

**Target1:** The bolt forms flaky orange rust.

**Target2:** The bolt stays free of rust.

Review: 13w / 13w; 6w / 6w. Matched passive-voice twin of `DC05a`.

### DC05i (skill=`rusting_and_moisture_corrosion` | sub=`metal_corrosion_and_tarnish_vs_inert_solids` | `mist_plate_copper_vs_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC05b` | parent=`DC05b`)

**Context1:** Owen leaves a bright copper plate in coastal mist for months.

**Context2:** Owen leaves a glass plate in coastal mist for months.

**Target1:** The plate builds green patina.

**Target2:** The plate stays bright and clean.

Review: 11w / 10w; 5w / 6w. Matched target-synonym twin of `DC05b` holding contexts fixed.

### DC06a (skill=`rusting_and_moisture_corrosion` | sub=`damp_and_salty_exposure_vs_dry_storage` | `wrench_grass_vs_drawer` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Leo leaves a bare steel wrench in wet grass for a full week.

**Context2:** Leo stores a bare steel wrench in a dry drawer for a full week.

**Target1:** The wrench turns rough with rust.

**Target2:** The wrench stays bright and smooth.

Review: 13w / 14w; 6w / 6w. Wet-grass vs dry-drawer contrast on a bare steel wrench; parent for `DC06g`.

### DC06b (skill=`rusting_and_moisture_corrosion` | sub=`damp_and_salty_exposure_vs_dry_storage` | `latch_rain_vs_dry_box` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Nora leaves a bright brass latch in outdoor rain for weeks.

**Context2:** Nora leaves a bright brass latch in a dry box for weeks.

**Target1:** The latch dulls with dark tarnish.

**Target2:** The latch keeps its bright gleam.

Review: 11w / 12w; 6w / 6w. Rain vs dry-box contrast on a brass latch; zero context negation, parent for `DC06h`.

### DC06c (skill=`rusting_and_moisture_corrosion` | sub=`damp_and_salty_exposure_vs_dry_storage` | `tag_salt_spray_vs_shelf` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A rider leaves a bare copper tag in coastal salt spray for months.

**Context2:** A rider stores a bare copper tag on a dry shelf for months.

**Target1:** The tag develops greenish patina.

**Target2:** The tag remains shiny and bright.

Review: 13w / 13w; 5w / 6w. Coastal salt-spray vs dry-shelf contrast on a copper tag.

### DC06d (skill=`rusting_and_moisture_corrosion` | sub=`damp_and_salty_exposure_vs_dry_storage` | `hinge_damp_locker_vs_cabinet` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Kate leaves a bare iron hinge in a damp locker for weeks.

**Context2:** Kate keeps a bare iron hinge in a dry cabinet for weeks.

**Target1:** The hinge builds flaky rust.

**Target2:** The hinge holds its smooth finish.

Review: 12w / 12w; 5w / 6w. Damp-locker vs dry-cabinet contrast on an iron hinge.

### DC06e (skill=`rusting_and_moisture_corrosion` | sub=`damp_and_salty_exposure_vs_dry_storage` | `knife_wet_sink_vs_rack` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Eli leaves a bare steel knife in a wet sink for days.

**Context2:** Eli sets a bare steel knife on a dry rack for days.

**Target1:** The blade forms orange spots.

**Target2:** The blade sits clean and bright.

Review: 12w / 12w; 5w / 6w. Wet-sink vs dry-rack contrast on a bare steel knife.

### DC06f (skill=`rusting_and_moisture_corrosion` | sub=`damp_and_salty_exposure_vs_dry_storage` | `nails_mist_vs_dry_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** For weeks, the left bare iron nail sits in damp mist and the right nail sits in dry air.

**Context2:** For weeks, the left bare iron nail sits in dry air and the right nail sits in damp mist.

**Target1:** The left nail rusts steadily.

**Target2:** The right nail rusts steadily.

Review: 19w / 19w; 5w / 5w. Exact word-bag object swap contrasting damp mist vs dry air on iron nails; parent for converse `DC06i`.

### DC06g (skill=`rusting_and_moisture_corrosion` | sub=`damp_and_salty_exposure_vs_dry_storage` | `wrench_grass_vs_drawer` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC06a` | parent=`DC06a`)

**Context1:** Leo sets a bare steel wrench in wet grass for a full week.

**Context2:** Leo puts a bare steel wrench in a dry drawer for a full week.

**Target1:** The wrench turns rough with rust.

**Target2:** The wrench stays bright and smooth.

Review: 13w / 14w; 6w / 6w. Matched synonym-predicate twin of `DC06a` replacing `leaves`/`stores` with `sets`/`puts`.

### DC06h (skill=`rusting_and_moisture_corrosion` | sub=`damp_and_salty_exposure_vs_dry_storage` | `latch_rain_vs_dry_box` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC06b` | parent=`DC06b`)

**Context1:** Nora leaves a bright brass latch in outdoor rain for weeks.

**Context2:** Nora leaves a bright brass latch in a dry box for weeks.

**Target1:** The latch does not stay bright.

**Target2:** The latch does not tarnish dark.

Review: 11w / 12w; 6w / 6w. Matched negated-target twin of `DC06b` with zero negation words in either context.

### DC06i (skill=`rusting_and_moisture_corrosion` | sub=`damp_and_salty_exposure_vs_dry_storage` | `nails_mist_vs_dry_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC06f` | parent=`DC06f`)

**Context1:** For weeks, the left bare iron nail sits in damp mist and the right nail sits in dry air.

**Context2:** For weeks, the left bare iron nail sits in dry air and the right nail sits in damp mist.

**Target1:** The right nail stays clean longer.

**Target2:** The left nail stays clean longer.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity twin of `DC06f` querying the clean nail.

### DC07a (skill=`rusting_and_moisture_corrosion` | sub=`oiled_waxed_and_painted_protection_vs_bare_metals` | `blade_bare_vs_motor_oil` | design=`coating_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/14, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A worker leaves a plain bare iron blade in rain for weeks.

**Context2:** A worker leaves an iron blade coated with motor oil in rain for weeks.

**Target1:** The blade builds flaky rust.

**Target2:** The blade stays smooth and clean.

Review: 12w / 14w; 5w / 6w. Rainy-weather blade contrast between bare iron vs motor-oiled iron; parent for `DC07g`.

### DC07b (skill=`rusting_and_moisture_corrosion` | sub=`oiled_waxed_and_painted_protection_vs_bare_metals` | `strip_bare_vs_soft_wax` | design=`coating_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A camper leaves a plain bare copper strip in damp mist for weeks.

**Context2:** A camper rubs soft wax on a copper strip in damp mist for weeks.

**Target1:** The strip develops dull patina.

**Target2:** The strip keeps its bright finish.

Review: 13w / 14w; 5w / 6w. Damp-mist copper contrast between bare vs soft-waxed copper; zero context negation, parent for `DC07h`.

### DC07c (skill=`rusting_and_moisture_corrosion` | sub=`oiled_waxed_and_painted_protection_vs_bare_metals` | `knob_bare_vs_nail_polish` | design=`coating_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Kate leaves a plain bare brass knob out in rain for weeks.

**Context2:** Kate coats a brass knob with nail polish out in rain for weeks.

**Target1:** The knob turns dark and dull.

**Target2:** The knob holds its bright shine.

Review: 12w / 13w; 6w / 6w. Outdoor-rain brass contrast between bare vs nail-polish-coated knob; parent for past-tense `DC07i`.

### DC07d (skill=`rusting_and_moisture_corrosion` | sub=`oiled_waxed_and_painted_protection_vs_bare_metals` | `tool_bare_vs_mineral_oil` | design=`coating_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ben stores a plain bare steel tool in a damp shed for weeks.

**Context2:** Ben wipes a steel tool with mineral oil in a damp shed for weeks.

**Target1:** The tool forms orange rust.

**Target2:** The tool remains clean and smooth.

Review: 13w / 14w; 5w / 6w. Damp-shed steel contrast between bare vs mineral-oiled tool.

### DC07e (skill=`rusting_and_moisture_corrosion` | sub=`oiled_waxed_and_painted_protection_vs_bare_metals` | `chain_bare_vs_cooking_oil` | design=`coating_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/13, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Omar leaves a bare iron chain in street rain for weeks.

**Context2:** Omar coats an iron chain with cooking oil in street rain for weeks.

**Target1:** The chain crusts with rough rust.

**Target2:** The chain sits smooth and clean.

Review: 11w / 13w; 6w / 6w. Rainy-street iron contrast between bare vs cooking-oiled chain.

### DC07f (skill=`rusting_and_moisture_corrosion` | sub=`oiled_waxed_and_painted_protection_vs_bare_metals` | `rails_bare_vs_wax_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Out in steady rain for weeks, the left steel rail is bare and the right rail wears soft wax.

**Context2:** Out in steady rain for weeks, the left steel rail wears soft wax and the right rail is bare.

**Target1:** The left rail grows rusty.

**Target2:** The right rail grows rusty.

Review: 19w / 19w; 5w / 5w. Exact word-bag object swap contrasting bare vs waxed steel rails; parent for converse `DC07j`.

### DC07g (skill=`rusting_and_moisture_corrosion` | sub=`oiled_waxed_and_painted_protection_vs_bare_metals` | `blade_bare_vs_motor_oil` | design=`coating_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/14, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC07a` | parent=`DC07a`)

**Context1:** A worker sets a plain bare iron blade in rain for weeks.

**Context2:** A worker sets an iron blade coated with motor oil in rain for weeks.

**Target1:** The blade builds flaky rust.

**Target2:** The blade stays smooth and clean.

Review: 12w / 14w; 5w / 6w. Matched synonym-predicate twin of `DC07a` replacing `leaves` with `sets`.

### DC07h (skill=`rusting_and_moisture_corrosion` | sub=`oiled_waxed_and_painted_protection_vs_bare_metals` | `strip_bare_vs_soft_wax` | design=`coating_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC07b` | parent=`DC07b`)

**Context1:** A camper leaves a plain bare copper strip in damp mist for weeks.

**Context2:** A camper rubs soft wax on a copper strip in damp mist for weeks.

**Target1:** The strip does not stay shiny.

**Target2:** The strip does not build patina.

Review: 13w / 14w; 6w / 6w. Matched negated-target twin of `DC07b` with zero negation words in either context.

### DC07i (skill=`rusting_and_moisture_corrosion` | sub=`oiled_waxed_and_painted_protection_vs_bare_metals` | `knob_bare_vs_nail_polish` | design=`coating_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC07c` | parent=`DC07c`)

**Context1:** Kate left a plain bare brass knob out in rain for weeks.

**Context2:** Kate coated a brass knob with nail polish out in rain for weeks.

**Target1:** The knob turned dark and dull.

**Target2:** The knob held its bright shine.

Review: 12w / 13w; 6w / 6w. Matched past-tense twin of `DC07c`.

### DC07j (skill=`rusting_and_moisture_corrosion` | sub=`oiled_waxed_and_painted_protection_vs_bare_metals` | `rails_bare_vs_wax_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC07f` | parent=`DC07f`)

**Context1:** Out in steady rain for weeks, the left steel rail is bare and the right rail wears soft wax.

**Context2:** Out in steady rain for weeks, the left steel rail wears soft wax and the right rail is bare.

**Target1:** The right rail stays clean longer.

**Target2:** The left rail stays clean longer.

Review: 19w / 19w; 6w / 6w. Matched converse-polarity twin of `DC07f` querying the clean rail.

### DC08a (skill=`rusting_and_moisture_corrosion` | sub=`reverse_corrosion_diagnosis` | `chain_iron_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Left outdoors in rain for weeks, a fence chain turns orange and flaky.

**Context2:** Left outdoors in rain for weeks, a fence chain stays smooth and clean.

**Target1:** The chain uses bare iron.

**Target2:** The chain uses hard plastic.

Review: 13w / 13w; 5w / 5w. Reverse outdoor-chain diagnosis contrasting bare iron vs hard plastic; parent for `DC08h`.

### DC08b (skill=`rusting_and_moisture_corrosion` | sub=`reverse_corrosion_diagnosis` | `saw_damp_vs_dry_reverse` | design=`outcome_swap__environment_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Stored for a month, a bare steel saw builds thick orange rust.

**Context2:** Stored for a month, a bare steel saw stays bright and smooth.

**Target1:** The saw sits in damp air.

**Target2:** The saw sits in dry air.

Review: 12w / 12w; 6w / 6w. Reverse storage-humidity diagnosis on a bare steel saw; parent for past-tense `DC08i`.

### DC08c (skill=`rusting_and_moisture_corrosion` | sub=`reverse_corrosion_diagnosis` | `strip_copper_vs_glass_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Left in coastal mist for months, a roof strip turns dull green.

**Context2:** Left in coastal mist for months, a roof strip stays clear and unchanged.

**Target1:** The strip consists of copper.

**Target2:** The strip consists of glass.

Review: 12w / 13w; 5w / 5w. Reverse coastal-patina diagnosis contrasting copper vs glass.

### DC08d (skill=`rusting_and_moisture_corrosion` | sub=`reverse_corrosion_diagnosis` | `hook_corrosion_vs_resistant_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`anonymous_substance`)

**Context1:** Left in damp outdoor air for weeks, a bare hook crusts with orange flakes.

**Context2:** Left in damp outdoor air for weeks, a bare hook stays completely clean.

**Target1:** The material corrodes in moisture.

**Target2:** The material resists moisture.

Review: 14w / 13w; 5w / 4w. Reverse moisture-corrosion diagnosis for an anonymous hook.

### DC08e (skill=`rusting_and_moisture_corrosion` | sub=`reverse_corrosion_diagnosis` | `latch_bare_vs_wax_reverse` | design=`outcome_swap__coating_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Left in rain for weeks, a brass latch turns dark and dull.

**Context2:** Left in rain for weeks, a brass latch keeps its bright shine.

**Target1:** The latch faces bare rain.

**Target2:** The latch wears soft wax.

Review: 12w / 12w; 5w / 5w. Reverse protective-wax diagnosis on an outdoor brass latch.

### DC08f (skill=`rusting_and_moisture_corrosion` | sub=`reverse_corrosion_diagnosis` | `bolts_steel_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Soaked equally in rain for weeks, the left bolt forms orange rust and the right bolt stays clean.

**Context2:** Soaked equally in rain for weeks, the left bolt stays clean and the right bolt forms orange rust.

**Target1:** The left bolt is bare steel.

**Target2:** The right bolt is bare steel.

Review: 18w / 18w; 6w / 6w. Exact word-bag object swap diagnosing which bolt is bare steel; parent for `DC08g`.

### DC08g (skill=`rusting_and_moisture_corrosion` | sub=`reverse_corrosion_diagnosis` | `bolts_steel_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC08f` | parent=`DC08f`)

**Context1:** Soaked equally in rain for weeks, the right bolt stays clean and the left bolt forms orange rust.

**Context2:** Soaked equally in rain for weeks, the right bolt forms orange rust and the left bolt stays clean.

**Target1:** The left bolt is bare steel.

**Target2:** The right bolt is bare steel.

Review: 18w / 18w; 6w / 6w. Strict mention-order twin of `DC08f`, preserving every word while naming the clean bolt first.

### DC08h (skill=`rusting_and_moisture_corrosion` | sub=`reverse_corrosion_diagnosis` | `chain_iron_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:7/7 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC08a` | parent=`DC08a`)

**Context1:** Left outdoors in rain for weeks, a fence chain turns orange and flaky.

**Context2:** Left outdoors in rain for weeks, a fence chain stays smooth and clean.

**Target1:** The chain is made of bare iron.

**Target2:** The chain is made of hard plastic.

Review: 13w / 13w; 7w / 7w. Matched target-synonym twin of `DC08a` holding contexts fixed.

### DC08i (skill=`rusting_and_moisture_corrosion` | sub=`reverse_corrosion_diagnosis` | `saw_damp_vs_dry_reverse` | design=`outcome_swap__environment_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`tense` | tense=`past` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC08b` | parent=`DC08b`)

**Context1:** Stored for a month, a bare steel saw built thick orange rust.

**Context2:** Stored for a month, a bare steel saw stayed bright and smooth.

**Target1:** The saw sat in damp air.

**Target2:** The saw sat in dry air.

Review: 12w / 12w; 6w / 6w. Matched past-tense twin of `DC08b`.

### DC09a (skill=`moisture_swelling_warping_and_uv_aging` | sub=`humid_air_caking_and_moisture_spoilage` | `dish_cotton_candy_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Maya leaves a dish of cotton candy open in humid summer air for an hour.

**Context2:** Maya leaves a dish of cotton candy sealed in humid summer air for an hour.

**Target1:** The candy collapses sticky.

**Target2:** The candy stays fluffy.

Review: 15w / 15w; 4w / 4w. Humid-air contrast between open vs sealed cotton candy; parent for passive `DC09j`.

### DC09b (skill=`moisture_swelling_warping_and_uv_aging` | sub=`humid_air_caking_and_moisture_spoilage` | `jar_brown_sugar_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Noah leaves a jar of brown sugar open in humid air for days.

**Context2:** Noah leaves a jar of brown sugar sealed in humid air for days.

**Target1:** The sugar cakes hard.

**Target2:** The sugar remains crumbly.

Review: 13w / 13w; 4w / 4w. Humid-air jar contrast between open vs sealed brown sugar; parent for `DC09k`.

### DC09c (skill=`moisture_swelling_warping_and_uv_aging` | sub=`humid_air_caking_and_moisture_spoilage` | `shaker_table_salt_open_vs_capped` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** A cook leaves a shaker of table salt open in humid coastal air for weeks.

**Context2:** A cook leaves a shaker of table salt capped in humid coastal air for weeks.

**Target1:** The salt clumps together.

**Target2:** The salt pours freely.

Review: 15w / 15w; 4w / 4w. Coastal-air shaker contrast between open vs capped table salt.

### DC09d (skill=`moisture_swelling_warping_and_uv_aging` | sub=`humid_air_caking_and_moisture_spoilage` | `box_baking_soda_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** A worker leaves a box of baking soda open in a damp basement for weeks.

**Context2:** A worker leaves a box of baking soda sealed in a damp basement for weeks.

**Target1:** The powder hardens lumpy.

**Target2:** The powder keeps loose.

Review: 15w / 15w; 4w / 4w. Damp-basement contrast between open vs sealed baking soda.

### DC09e (skill=`moisture_swelling_warping_and_uv_aging` | sub=`humid_air_caking_and_moisture_spoilage` | `tin_instant_coffee_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** At camp, Leo leaves a tin of instant coffee open in humid air for days.

**Context2:** At camp, Leo leaves a tin of instant coffee sealed in humid air for days.

**Target1:** The granules stick solid.

**Target2:** The granules shake free.

Review: 15w / 15w; 4w / 4w. Camp-tin contrast between open vs sealed instant coffee.

### DC09f (skill=`moisture_swelling_warping_and_uv_aging` | sub=`humid_air_caking_and_moisture_spoilage` | `bowl_sugar_vs_dry_sand_humid` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Nora leaves a bowl of granulated sugar open in steamy air for days.

**Context2:** Nora leaves a bowl of dry sand open in steamy air for days.

**Target1:** The grains lump tight.

**Target2:** The grains roll loose.

Review: 13w / 13w; 4w / 4w. Steamy-air contrast between granulated sugar vs dry sand.

### DC09g (skill=`moisture_swelling_warping_and_uv_aging` | sub=`humid_air_caking_and_moisture_spoilage` | `pouch_drink_mix_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Kate leaves a pouch of drink mix open in a damp locker for weeks.

**Context2:** Kate leaves a pouch of drink mix sealed in a damp locker for weeks.

**Target1:** The mix turns chunky.

**Target2:** The mix flows smoothly.

Review: 14w / 14w; 4w / 4w. Damp-locker contrast between open vs sealed drink mix.

### DC09h (skill=`moisture_swelling_warping_and_uv_aging` | sub=`humid_air_caking_and_moisture_spoilage` | `bowls_bath_salts_vs_gravel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:4/4 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Left open in humid air for weeks, the left bowl holds bath salts and the right bowl holds gravel.

**Context2:** Left open in humid air for weeks, the left bowl holds gravel and the right bowl holds bath salts.

**Target1:** The left bowl solidifies.

**Target2:** The right bowl solidifies.

Review: 19w / 19w; 4w / 4w. Exact word-bag object swap contrasting bath salts vs gravel in humid air; parent for `DC09i`.

### DC09i (skill=`moisture_swelling_warping_and_uv_aging` | sub=`humid_air_caking_and_moisture_spoilage` | `bowls_bath_salts_vs_gravel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:4/4 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance` | matched=`DC09h` | parent=`DC09h`)

**Context1:** Left open in humid air for weeks, the right bowl holds gravel and the left bowl holds bath salts.

**Context2:** Left open in humid air for weeks, the right bowl holds bath salts and the left bowl holds gravel.

**Target1:** The left bowl solidifies.

**Target2:** The right bowl solidifies.

Review: 19w / 19w; 4w / 4w. Strict mention-order twin of `DC09h`, preserving every word while naming the right bowl first.

### DC09j (skill=`moisture_swelling_warping_and_uv_aging` | sub=`humid_air_caking_and_moisture_spoilage` | `dish_cotton_candy_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/4 | control=`context_voice` | context_voice=`passive` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance` | matched=`DC09a` | parent=`DC09a`)

**Context1:** A dish of cotton candy is left open in humid summer air for an hour by Maya.

**Context2:** A dish of cotton candy is left sealed in humid summer air for an hour by Maya.

**Target1:** The candy collapses sticky.

**Target2:** The candy stays fluffy.

Review: 17w / 17w; 4w / 4w. Matched passive-voice twin of `DC09a`.

### DC09k (skill=`moisture_swelling_warping_and_uv_aging` | sub=`humid_air_caking_and_moisture_spoilage` | `jar_brown_sugar_open_vs_sealed` | design=`enclosure_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance` | matched=`DC09b` | parent=`DC09b`)

**Context1:** Noah leaves a jar of brown sugar open in humid air for days.

**Context2:** Noah leaves a jar of brown sugar sealed in humid air for days.

**Target1:** The sugar clumps hard.

**Target2:** The sugar stays loose.

Review: 13w / 13w; 4w / 4w. Matched target-synonym twin of `DC09b` holding contexts fixed.

### DC10a (skill=`moisture_swelling_warping_and_uv_aging` | sub=`moisture_swelling_warping_and_hydration` | `door_oak_wood_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A carpenter leaves an unfinished oak wood door in a damp shed for weeks.

**Context2:** A carpenter leaves a hard plastic door in a damp shed for weeks.

**Target1:** The door jams in its frame.

**Target2:** The door swings in its frame.

Review: 14w / 13w; 6w / 6w. Damp-shed contrast between unfinished oak wood vs hard plastic door; parent for `DC10i`.

### DC10b (skill=`moisture_swelling_warping_and_uv_aging` | sub=`moisture_swelling_warping_and_hydration` | `panel_cardboard_vs_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo leaves a flat cardboard panel on a damp porch for days.

**Context2:** Leo leaves a flat glass panel on a damp porch for days.

**Target1:** The panel curls along the edge.

**Target2:** The panel lies flat and smooth.

Review: 12w / 12w; 6w / 6w. Damp-porch contrast between cardboard vs glass panel; zero context negation, parent for `DC10j`.

### DC10c (skill=`moisture_swelling_warping_and_uv_aging` | sub=`moisture_swelling_warping_and_hydration` | `poster_paper_vs_vinyl_tarp` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A clerk hangs a flat paper poster in humid rain mist for days.

**Context2:** A clerk hangs a vinyl tarp poster in humid rain mist for days.

**Target1:** The poster ripples unevenly.

**Target2:** The poster stays smooth.

Review: 13w / 13w; 4w / 4w. Rain-mist contrast between paper vs vinyl tarp poster.

### DC10d (skill=`moisture_swelling_warping_and_uv_aging` | sub=`moisture_swelling_warping_and_hydration` | `strap_leather_vs_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Owen soaks a leather strap in rainwater and dries it outside.

**Context2:** Owen soaks a silicone strap in rainwater and dries it outside.

**Target1:** The strap shrinks tight.

**Target2:** The strap keeps its size.

Review: 11w / 11w; 4w / 5w. Wet-dry contrast between leather vs silicone strap.

### DC10e (skill=`moisture_swelling_warping_and_uv_aging` | sub=`moisture_swelling_warping_and_hydration` | `bowl_beans_vs_gravel` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Nora soaks a bowl of dried beans in water for hours.

**Context2:** Nora soaks a bowl of gravel in water for hours.

**Target1:** The pieces swell soft.

**Target2:** The pieces remain hard.

Review: 11w / 10w; 4w / 4w. Water-soak contrast between dried beans vs gravel.

### DC10f (skill=`moisture_swelling_warping_and_uv_aging` | sub=`moisture_swelling_warping_and_hydration` | `cup_pasta_vs_beads` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A cook soaks a cup of dry pasta in water for hours.

**Context2:** A cook soaks a cup of plastic beads in water for hours.

**Target1:** The pieces soften and bend.

**Target2:** The pieces hold stiff shape.

Review: 12w / 12w; 5w / 5w. Water-soak contrast between dry pasta vs plastic beads.

### DC10g (skill=`moisture_swelling_warping_and_uv_aging` | sub=`moisture_swelling_warping_and_hydration` | `mug_rice_vs_granite` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Zara soaks a mug of dry rice in water for hours.

**Context2:** Zara soaks a mug of granite chips in water for hours.

**Target1:** The grains puff up soft.

**Target2:** The grains sit small and firm.

Review: 11w / 11w; 5w / 6w. Water-soak contrast between dry rice vs granite chips.

### DC10h (skill=`moisture_swelling_warping_and_uv_aging` | sub=`moisture_swelling_warping_and_hydration` | `planks_oak_wood_vs_aluminum_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Left in damp air for weeks, the left plank is oak wood and the right plank is aluminum.

**Context2:** Left in damp air for weeks, the left plank is aluminum and the right plank is oak wood.

**Target1:** The left plank warps.

**Target2:** The right plank warps.

Review: 18w / 18w; 4w / 4w. Exact word-bag object swap contrasting oak wood vs aluminum plank; parent for converse `DC10k`.

### DC10i (skill=`moisture_swelling_warping_and_uv_aging` | sub=`moisture_swelling_warping_and_hydration` | `door_oak_wood_vs_plastic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC10a` | parent=`DC10a`)

**Context1:** A carpenter keeps an unfinished oak wood door in a damp shed for weeks.

**Context2:** A carpenter keeps a hard plastic door in a damp shed for weeks.

**Target1:** The door jams in its frame.

**Target2:** The door swings in its frame.

Review: 14w / 13w; 6w / 6w. Matched synonym-predicate twin of `DC10a` replacing `leaves` with `keeps`.

### DC10j (skill=`moisture_swelling_warping_and_uv_aging` | sub=`moisture_swelling_warping_and_hydration` | `panel_cardboard_vs_glass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC10b` | parent=`DC10b`)

**Context1:** Leo leaves a flat cardboard panel on a damp porch for days.

**Context2:** Leo leaves a flat glass panel on a damp porch for days.

**Target1:** The panel does not stay flat.

**Target2:** The panel does not curl up.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `DC10b` with zero negation words in either context.

### DC10k (skill=`moisture_swelling_warping_and_uv_aging` | sub=`moisture_swelling_warping_and_hydration` | `planks_oak_wood_vs_aluminum_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC10h` | parent=`DC10h`)

**Context1:** Left in damp air for weeks, the left plank is oak wood and the right plank is aluminum.

**Context2:** Left in damp air for weeks, the left plank is aluminum and the right plank is oak wood.

**Target1:** The right plank stays flat.

**Target2:** The left plank stays flat.

Review: 18w / 18w; 5w / 5w. Matched converse-polarity twin of `DC10h` querying the flat plank.

### DC11a (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `band_rubber_sun_vs_drawer` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Leo leaves a rubber band on a sunny windowsill for months.

**Context2:** Leo leaves a rubber band in a dark drawer for months.

**Target1:** The band turns brittle.

**Target2:** The band stays stretchy.

Review: 11w / 11w; 4w / 4w. Sunny-windowsill vs dark-drawer contrast on rubber band; parent for `DC11i`.

### DC11b (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `sign_canvas_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Harsh summer sun beats on a dyed canvas sign for months.

**Context2:** Harsh summer sun beats on a glazed ceramic sign for months.

**Target1:** The sign fades pale.

**Target2:** The sign keeps bright color.

Review: 11w / 11w; 4w / 5w. Outdoor sun contrast between dyed canvas vs glazed ceramic sign; zero context negation, parent for `DC11j`.

### DC11c (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `chart_paper_sun_vs_cabinet` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A worker hangs a white paper chart in harsh window sun for months.

**Context2:** A worker stores a white paper chart in a dark cabinet for months.

**Target1:** The sheet dulls yellow.

**Target2:** The sheet remains crisp white.

Review: 13w / 13w; 4w / 5w. Window-sun vs dark-cabinet contrast on white paper chart; parent for past-tense `DC11k`.

### DC11d (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `sign_cloth_sun_vs_shade` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A vendor hangs a dyed cotton cloth sign in harsh outdoor sun for months.

**Context2:** A vendor hangs a dyed cotton cloth sign in deep indoor shade for months.

**Target1:** The sign bleaches pale.

**Target2:** The sign holds deep color.

Review: 14w / 14w; 4w / 5w. Outdoor sun vs indoor shade contrast on dyed cotton cloth sign.

### DC11e (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `strap_leather_sun_vs_pack` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Priya leaves a bare leather strap on a sunny rock for months.

**Context2:** Priya keeps a bare leather strap inside a shaded pack for months.

**Target1:** The strap dries stiff and cracked.

**Target2:** The strap feels soft and supple.

Review: 12w / 12w; 6w / 6w. Sunny-rock vs shaded-pack contrast on bare leather strap.

### DC11f (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `bucket_plastic_vs_steel` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Jude leaves a hard plastic bucket in blazing outdoor sun for years.

**Context2:** Jude leaves a steel bucket in blazing outdoor sun for years.

**Target1:** The bucket weakens and splits.

**Target2:** The bucket endures solid.

Review: 12w / 11w; 5w / 4w. Multi-year sun contrast between hard plastic vs steel bucket.

### DC11g (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `tarp_vinyl_sun_vs_shed` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A crew leaves a vinyl tarp in blazing outdoor sun for months.

**Context2:** A crew leaves a vinyl tarp in a dark shed for months.

**Target1:** The tarp cracks along folds.

**Target2:** The tarp lasts smooth and tough.

Review: 12w / 12w; 5w / 6w. Outdoor sun vs dark shed contrast on vinyl tarp.

### DC11h (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `panels_cardboard_vs_glass_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/4 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Left in harsh sun for months, the left panel is cardboard and the right panel is glass.

**Context2:** Left in harsh sun for months, the left panel is glass and the right panel is cardboard.

**Target1:** The left panel discolors.

**Target2:** The right panel discolors.

Review: 17w / 17w; 4w / 4w. Exact word-bag object swap contrasting cardboard vs glass in harsh sun; parent for converse `DC11l`.

### DC11i (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `band_rubber_sun_vs_drawer` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DC11a` | parent=`DC11a`)

**Context1:** Leo keeps a rubber band on a sunny windowsill for months.

**Context2:** Leo keeps a rubber band in a dark drawer for months.

**Target1:** The band turns brittle.

**Target2:** The band stays stretchy.

Review: 11w / 11w; 4w / 4w. Matched synonym-predicate twin of `DC11a` replacing `leaves` with `keeps`.

### DC11j (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `sign_canvas_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC11b` | parent=`DC11b`)

**Context1:** Harsh summer sun beats on a dyed canvas sign for months.

**Context2:** Harsh summer sun beats on a glazed ceramic sign for months.

**Target1:** The sign does not keep color.

**Target2:** The sign does not fade pale.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `DC11b` with zero negation words in either context.

### DC11k (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `chart_paper_sun_vs_cabinet` | design=`environment_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DC11c` | parent=`DC11c`)

**Context1:** A worker hung a white paper chart in harsh window sun for months.

**Context2:** A worker stored a white paper chart in a dark cabinet for months.

**Target1:** The sheet dulled yellow.

**Target2:** The sheet remained crisp white.

Review: 13w / 13w; 4w / 5w. Matched past-tense twin of `DC11c`.

### DC11l (skill=`moisture_swelling_warping_and_uv_aging` | sub=`sunlight_uv_fading_and_weather_embrittlement` | `panels_cardboard_vs_glass_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC11h` | parent=`DC11h`)

**Context1:** Left in harsh sun for months, the left panel is cardboard and the right panel is glass.

**Context2:** Left in harsh sun for months, the left panel is glass and the right panel is cardboard.

**Target1:** The right panel stays clear longer.

**Target2:** The left panel stays clear longer.

Review: 17w / 17w; 6w / 6w. Matched converse-polarity twin of `DC11h` querying the clear glass panel.

### DC12a (skill=`moisture_swelling_warping_and_uv_aging` | sub=`reverse_environmental_aging_diagnosis` | `strap_sun_vs_shade_reverse` | design=`outcome_swap__environment_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** After months by a window, a rubber strap turns brittle and snaps.

**Context2:** After months by a window, a rubber strap stays soft and stretches.

**Target1:** The strap sits in harsh sun.

**Target2:** The strap sits in deep shade.

Review: 12w / 12w; 6w / 6w. Reverse sunlight-embrittlement diagnosis on a rubber strap; parent for `DC12j`.

### DC12b (skill=`moisture_swelling_warping_and_uv_aging` | sub=`reverse_environmental_aging_diagnosis` | `panel_wood_vs_aluminum_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** After damp weeks in a shed, a flat door panel swells tight and warps.

**Context2:** After damp weeks in a shed, a flat door panel stays flat and straight.

**Target1:** The panel consists of oak wood.

**Target2:** The panel consists of aluminum.

Review: 14w / 14w; 6w / 5w. Reverse damp-shed panel diagnosis contrasting oak wood vs aluminum; parent for past-tense `DC12k`.

### DC12c (skill=`moisture_swelling_warping_and_uv_aging` | sub=`reverse_environmental_aging_diagnosis` | `salt_lid_presence_reverse` | design=`outcome_swap__enclosure_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Stored for weeks in humid air, a jar of table salt cakes into hard lumps.

**Context2:** Stored for weeks in humid air, a jar of table salt stays loose and fine.

**Target1:** The jar lacks a lid.

**Target2:** The jar wears a lid.

Review: 15w / 15w; 5w / 5w. Reverse humid-air salt caking diagnosis for open vs lidded storage.

### DC12d (skill=`moisture_swelling_warping_and_uv_aging` | sub=`reverse_environmental_aging_diagnosis` | `sign_canvas_vs_ceramic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** After months in harsh outdoor sun, a bright sign fades pale and worn.

**Context2:** After months in harsh outdoor sun, a bright sign keeps its bright color.

**Target1:** The sign uses dyed canvas.

**Target2:** The sign uses ceramic.

Review: 13w / 13w; 5w / 4w. Reverse sun-fading diagnosis contrasting dyed canvas vs ceramic.

### DC12e (skill=`moisture_swelling_warping_and_uv_aging` | sub=`reverse_environmental_aging_diagnosis` | `bowl_beans_vs_gravel_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Soaked in a bowl of water for hours, small dry pieces swell plump and soft.

**Context2:** Soaked in a bowl of water for hours, small dry pieces stay small and hard.

**Target1:** The bowl holds dried beans.

**Target2:** The bowl holds gravel.

Review: 15w / 15w; 5w / 4w. Reverse water-soaking hydration diagnosis contrasting dried beans vs gravel.

### DC12f (skill=`moisture_swelling_warping_and_uv_aging` | sub=`reverse_environmental_aging_diagnosis` | `dish_baking_soda_vs_sand_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/16, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Left open in a dish in humid air for weeks, white grains clump solid.

**Context2:** Left open in a dish in humid air for weeks, white grains stay loose and dry.

**Target1:** The dish carries baking soda.

**Target2:** The dish carries dry sand.

Review: 14w / 16w; 5w / 5w. Reverse humid-air caking diagnosis contrasting baking soda vs dry sand.

### DC12g (skill=`moisture_swelling_warping_and_uv_aging` | sub=`reverse_environmental_aging_diagnosis` | `sheet_damp_uptake_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** After days on a damp porch, a flat sheet curls and ripples.

**Context2:** After days on a damp porch, a flat sheet remains flat and even.

**Target1:** The sheet absorbs ambient dampness.

**Target2:** The sheet resists ambient dampness.

Review: 12w / 13w; 5w / 5w. Reverse damp-warping property diagnosis for an anonymous sheet.

### DC12h (skill=`moisture_swelling_warping_and_uv_aging` | sub=`reverse_environmental_aging_diagnosis` | `strips_rubber_sun_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Left in harsh sun for months, the left strip turns brittle and the right strip stays flexible.

**Context2:** Left in harsh sun for months, the left strip stays flexible and the right strip turns brittle.

**Target1:** The left strip is rubber.

**Target2:** The right strip is rubber.

Review: 17w / 17w; 5w / 5w. Exact word-bag object swap diagnosing which strip is rubber; parent for `DC12i`.

### DC12i (skill=`moisture_swelling_warping_and_uv_aging` | sub=`reverse_environmental_aging_diagnosis` | `strips_rubber_sun_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DC12h` | parent=`DC12h`)

**Context1:** Left in harsh sun for months, the right strip stays flexible and the left strip turns brittle.

**Context2:** Left in harsh sun for months, the right strip turns brittle and the left strip stays flexible.

**Target1:** The left strip is rubber.

**Target2:** The right strip is rubber.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `DC12h`, preserving every word while naming the flexible strip first.

### DC12j (skill=`moisture_swelling_warping_and_uv_aging` | sub=`reverse_environmental_aging_diagnosis` | `strap_sun_vs_shade_reverse` | design=`outcome_swap__environment_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DC12a` | parent=`DC12a`)

**Context1:** After months by a window, a rubber strap turns brittle and snaps.

**Context2:** After months by a window, a rubber strap stays soft and stretches.

**Target1:** The strap faces direct sun.

**Target2:** The strap rests in shade.

Review: 12w / 12w; 5w / 5w. Matched target-synonym twin of `DC12a` holding contexts fixed.

### DC12k (skill=`moisture_swelling_warping_and_uv_aging` | sub=`reverse_environmental_aging_diagnosis` | `panel_wood_vs_aluminum_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:6/5 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC12b` | parent=`DC12b`)

**Context1:** After damp weeks in a shed, a flat door panel swelled tight and warped.

**Context2:** After damp weeks in a shed, a flat door panel stayed flat and straight.

**Target1:** The panel consisted of oak wood.

**Target2:** The panel consisted of aluminum.

Review: 14w / 14w; 6w / 5w. Matched past-tense twin of `DC12b`.

### DC13a (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `coats_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`DC13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`DC13b`)

**Context1:** Sitting open for days, the left coat is thin wet paint and the right coat is thick mineral oil.

**Context2:** Sitting open for days, the right coat is thin wet paint and the left coat is thick mineral oil.

**Target1:** The left coat dries hard.

**Target2:** The right coat dries hard.

Review: 19w / 19w; 5w / 5w. Grid `DC13` aligned cell (`thin` paired with drying wet paint, `thick` with non-drying mineral oil), correct entity first; parent for `DC13i`.

### DC13b (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `coats_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`DC13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`DC13a`)

**Context1:** Sitting open for days, the left coat is thick wet paint and the right coat is thin mineral oil.

**Context2:** Sitting open for days, the right coat is thick wet paint and the left coat is thin mineral oil.

**Target1:** The left coat dries hard.

**Target2:** The right coat dries hard.

Review: 19w / 19w; 5w / 5w. Grid `DC13` conflicting cell (`thick` paired with drying wet paint, `thin` with non-drying mineral oil), correct entity first; parent for `DC13j`.

### DC13c (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `tile_thick_epoxy_vs_thin_olive_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya spreads a thick coat of epoxy on a tile for hours.

**Context2:** Maya spreads a thin coat of olive oil on a tile for hours.

**Target1:** The coat cures solid.

**Target2:** The coat stays oily.

Review: 12w / 13w; 4w / 4w. Conflicting thickness cue contrasting thick epoxy vs thin olive oil; parent for passive `DC13k`.

### DC13d (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `board_thick_wood_glue_vs_thin_baby_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo brushes a thick layer of wood glue onto a board for hours.

**Context2:** Leo brushes a thin layer of baby oil onto a board for hours.

**Target1:** The layer hardens firm.

**Target2:** The layer remains wet.

Review: 13w / 13w; 4w / 4w. Conflicting thickness cue contrasting thick wood glue vs thin baby oil; parent for `DC13l`.

### DC13e (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `bench_thick_varnish_vs_thin_cooking_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Kate applies a thick coat of varnish to a bench for a full day.

**Context2:** Kate applies a thin coat of cooking oil to a bench for a full day.

**Target1:** The film sets glossy.

**Target2:** The film smears slick.

Review: 14w / 15w; 4w / 4w. Conflicting thickness cue contrasting thick varnish vs thin cooking oil.

### DC13f (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `sign_thick_shellac_vs_thin_motor_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A painter coats a sign with thick shellac for hours.

**Context2:** A painter coats a sign with thin motor oil for hours.

**Target1:** The glaze stiffens crisp.

**Target2:** The glaze keeps greasy.

Review: 10w / 11w; 4w / 4w. Conflicting thickness cue contrasting thick shellac vs thin motor oil.

### DC13g (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `brick_thick_mortar_vs_thin_peanut_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora trowels a thick patch of wet mortar onto a brick for a full day.

**Context2:** Nora trowels a thin patch of peanut oil onto a brick for a full day.

**Target1:** The patch turns rigid.

**Target2:** The patch sits oily.

Review: 15w / 15w; 4w / 4w. Conflicting thickness cue contrasting thick wet mortar vs thin peanut oil.

### DC13h (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `beads_thick_caulk_vs_thin_oil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sitting open for days, the left bead is thick caulk and the right bead is thin mineral oil.

**Context2:** Sitting open for days, the left bead is thin mineral oil and the right bead is thick caulk.

**Target1:** The left bead firms up.

**Target2:** The right bead firms up.

Review: 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting thick caulk vs thin mineral oil.

### DC13i (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `coats_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`DC13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`DC13a` | parent=`DC13a`)

**Context1:** Sitting open for days, the right coat is thick mineral oil and the left coat is thin wet paint.

**Context2:** Sitting open for days, the left coat is thick mineral oil and the right coat is thin wet paint.

**Target1:** The left coat dries hard.

**Target2:** The right coat dries hard.

Review: 19w / 19w; 5w / 5w. Grid `DC13` aligned cell, correct entity second.

### DC13j (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `coats_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`DC13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`DC13b` | parent=`DC13b`)

**Context1:** Sitting open for days, the right coat is thin mineral oil and the left coat is thick wet paint.

**Context2:** Sitting open for days, the left coat is thin mineral oil and the right coat is thick wet paint.

**Target1:** The left coat dries hard.

**Target2:** The right coat dries hard.

Review: 19w / 19w; 5w / 5w. Grid `DC13` conflicting cell, correct entity second.

### DC13k (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `tile_thick_epoxy_vs_thin_olive_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:4/4 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC13c` | parent=`DC13c`)

**Context1:** A thick coat of epoxy is spread on a tile for hours by Maya.

**Context2:** A thin coat of olive oil is spread on a tile for hours by Maya.

**Target1:** The coat cures solid.

**Target2:** The coat stays oily.

Review: 14w / 15w; 4w / 4w. Matched passive-voice twin of `DC13c`.

### DC13l (skill=`aging_and_curing_dissociation` | sub=`thickness_vs_curing_chemistry` | `board_thick_wood_glue_vs_thin_baby_oil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC13d` | parent=`DC13d`)

**Context1:** Leo spreads a thick layer of wood glue onto a board for hours.

**Context2:** Leo spreads a thin layer of baby oil onto a board for hours.

**Target1:** The layer hardens firm.

**Target2:** The layer remains wet.

Review: 13w / 13w; 4w / 4w. Matched synonym-predicate twin of `DC13d` replacing `brushes` with `spreads`.

### DC14a (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `bolt_heavy_cast_iron_vs_light_aluminum` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Maya leaves a heavy cast iron bolt in outdoor rain for weeks.

**Context2:** Maya leaves a light aluminum bolt in outdoor rain for weeks.

**Target1:** The bolt turns rough with rust.

**Target2:** The bolt stays free of rust.

Review: 12w / 11w; 6w / 6w. Conflicting weight cue contrasting heavy cast iron vs light aluminum bolt; parent for `DC14i`.

### DC14b (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `ring_heavy_steel_vs_soft_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen leaves a heavy steel ring in steady rain for weeks.

**Context2:** Owen leaves a soft silicone ring in steady rain for weeks.

**Target1:** The ring builds flaky rust.

**Target2:** The ring remains smooth.

Review: 11w / 11w; 5w / 4w. Conflicting weight cue contrasting heavy steel vs soft silicone ring; zero context negation, parent for `DC14j`.

### DC14c (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `chain_heavy_iron_vs_light_titanium` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A worker leaves a heavy iron chain in damp air for weeks.

**Context2:** A worker leaves a light titanium chain in damp air for weeks.

**Target1:** The chain forms orange rust.

**Target2:** The chain keeps clean.

Review: 12w / 12w; 5w / 4w. Conflicting weight cue contrasting heavy iron vs light titanium chain; parent for past-tense `DC14l`.

### DC14d (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `plaque_heavy_bronze_vs_light_acrylic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Mia leaves a heavy bronze plaque in coastal mist for months.

**Context2:** Mia leaves a light acrylic plaque in coastal mist for months.

**Target1:** The plaque develops green patina.

**Target2:** The plaque holds clear finish.

Review: 11w / 11w; 5w / 5w. Conflicting weight cue contrasting heavy bronze vs light acrylic plaque.

### DC14e (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `knob_hard_brass_vs_soft_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A vendor leaves a hard brass knob in rainy air for weeks.

**Context2:** A vendor leaves a soft rubber knob in rainy air for weeks.

**Target1:** The knob darkens with tarnish.

**Target2:** The knob sits clean.

Review: 12w / 12w; 5w / 4w. Conflicting hardness cue contrasting hard brass vs soft rubber knob.

### DC14f (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `latch_heavy_cast_iron_vs_light_fiberglass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Eli leaves a heavy cast iron latch in wet weather for weeks.

**Context2:** Eli leaves a light fiberglass latch in wet weather for weeks.

**Target1:** The latch crusts with rust.

**Target2:** The latch endures smooth.

Review: 12w / 11w; 5w / 4w. Conflicting weight cue contrasting heavy cast iron vs light fiberglass latch.

### DC14g (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `clasp_hard_silver_vs_light_porcelain` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Priya leaves a hard silver clasp in damp air for months.

**Context2:** Priya leaves a light porcelain clasp in damp air for months.

**Target1:** The clasp dulls dark.

**Target2:** The clasp shines bright.

Review: 11w / 11w; 4w / 4w. Conflicting hardness cue contrasting hard silver vs light porcelain clasp.

### DC14h (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `bolts_heavy_iron_vs_light_gold_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Left in outdoor rain for weeks, the left bolt is heavy iron and the right bolt is light gold.

**Context2:** Left in outdoor rain for weeks, the left bolt is light gold and the right bolt is heavy iron.

**Target1:** The left bolt corrodes.

**Target2:** The right bolt corrodes.

Review: 19w / 19w; 4w / 4w. Exact word-bag object swap contrasting heavy iron vs light gold bolt; parent for converse `DC14k`.

### DC14i (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `bolt_heavy_cast_iron_vs_light_aluminum` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC14a` | parent=`DC14a`)

**Context1:** Maya leaves a heavy cast iron bolt in outdoor rain for weeks.

**Context2:** Maya leaves a light aluminum bolt in outdoor rain for weeks.

**Target1:** The bolt builds flaky rust.

**Target2:** The bolt remains clean.

Review: 12w / 11w; 5w / 4w. Matched target-synonym twin of `DC14a` holding contexts fixed.

### DC14j (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `ring_heavy_steel_vs_soft_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC14b` | parent=`DC14b`)

**Context1:** Owen leaves a heavy steel ring in steady rain for weeks.

**Context2:** Owen leaves a soft silicone ring in steady rain for weeks.

**Target1:** The ring does not stay smooth.

**Target2:** The ring does not form rust.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `DC14b` with zero negation words in either context.

### DC14k (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `bolts_heavy_iron_vs_light_gold_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC14h` | parent=`DC14h`)

**Context1:** Left in outdoor rain for weeks, the left bolt is heavy iron and the right bolt is light gold.

**Context2:** Left in outdoor rain for weeks, the left bolt is light gold and the right bolt is heavy iron.

**Target1:** The right bolt stays clean.

**Target2:** The left bolt stays clean.

Review: 19w / 19w; 5w / 5w. Matched converse-polarity twin of `DC14h` querying the clean bolt.

### DC14l (skill=`aging_and_curing_dissociation` | sub=`heavy_hard_metal_vs_corrosion_resistance` | `chain_heavy_iron_vs_light_titanium` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/4 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC14c` | parent=`DC14c`)

**Context1:** A worker left a heavy iron chain in damp air for weeks.

**Context2:** A worker left a light titanium chain in damp air for weeks.

**Target1:** The chain formed orange rust.

**Target2:** The chain kept clean.

Review: 12w / 12w; 5w / 4w. Matched past-tense twin of `DC14c`.

### DC15a (skill=`aging_and_curing_dissociation` | sub=`stiff_organic_solids_vs_flexible_moisture_stability` | `sheet_thick_cardboard_vs_thin_tarp` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo leaves a thick cardboard sheet on a damp porch for days.

**Context2:** Leo leaves a thin vinyl tarp sheet on a damp porch for days.

**Target1:** The sheet curls out of flat.

**Target2:** The sheet lies smooth and flat.

Review: 12w / 13w; 6w / 6w. Conflicting thickness cue contrasting thick cardboard vs thin vinyl tarp; parent for `DC15i`.

### DC15b (skill=`aging_and_curing_dissociation` | sub=`stiff_organic_solids_vs_flexible_moisture_stability` | `strip_stiff_oak_vs_flexible_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora leaves a stiff oak wood strip in damp shed air for weeks.

**Context2:** Nora leaves a flexible silicone strip in damp shed air for weeks.

**Target1:** The strip swells and warps.

**Target2:** The strip keeps its shape.

Review: 13w / 12w; 5w / 5w. Conflicting stiffness cue contrasting stiff oak wood vs flexible silicone; zero context negation, parent for `DC15j`.

### DC15c (skill=`aging_and_curing_dissociation` | sub=`stiff_organic_solids_vs_flexible_moisture_stability` | `panel_thick_plywood_vs_thin_fiberglass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A carpenter leaves a thick plywood panel in damp air for weeks.

**Context2:** A carpenter leaves a thin fiberglass panel in damp air for weeks.

**Target1:** The panel bows unevenly.

**Target2:** The panel stays straight.

Review: 12w / 12w; 4w / 4w. Conflicting thickness cue contrasting thick plywood vs thin fiberglass; parent for past-tense `DC15k`.

### DC15d (skill=`aging_and_curing_dissociation` | sub=`stiff_organic_solids_vs_flexible_moisture_stability` | `strip_stiff_bamboo_vs_flexible_rubber` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Zara leaves a stiff bamboo strip in rainy mist for weeks.

**Context2:** Zara leaves a flexible rubber strip in rainy mist for weeks.

**Target1:** The strip twists out of shape.

**Target2:** The strip holds true shape.

Review: 11w / 11w; 6w / 5w. Conflicting stiffness cue contrasting stiff bamboo vs flexible rubber strip.

### DC15e (skill=`aging_and_curing_dissociation` | sub=`stiff_organic_solids_vs_flexible_moisture_stability` | `door_thick_pine_vs_thin_aluminum` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A clerk leaves a thick pine wood door in a damp shed for weeks.

**Context2:** A clerk leaves a thin aluminum door in a damp shed for weeks.

**Target1:** The door jams inside the frame.

**Target2:** The door swings inside the frame.

Review: 14w / 13w; 6w / 6w. Conflicting thickness cue contrasting thick pine wood vs thin aluminum door.

### DC15f (skill=`aging_and_curing_dissociation` | sub=`stiff_organic_solids_vs_flexible_moisture_stability` | `sheet_stiff_paper_vs_thin_wrap` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** A vendor leaves a stiff paper sheet on a damp porch for days.

**Context2:** A vendor leaves a thin plastic wrap sheet on a damp porch for days.

**Target1:** The sheet ripples unevenly.

**Target2:** The sheet remains smooth.

Review: 13w / 14w; 4w / 4w. Conflicting stiffness cue contrasting stiff paper vs thin plastic wrap sheet.

### DC15g (skill=`aging_and_curing_dissociation` | sub=`stiff_organic_solids_vs_flexible_moisture_stability` | `pieces_hard_pasta_vs_soft_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Jude soaks hard dry pasta pieces in water for hours.

**Context2:** Jude soaks soft silicone pieces in water for hours.

**Target1:** The pieces soften completely.

**Target2:** The pieces sit unchanged.

Review: 10w / 9w; 4w / 4w. Conflicting hardness cue contrasting hard dry pasta vs soft silicone pieces.

### DC15h (skill=`aging_and_curing_dissociation` | sub=`stiff_organic_solids_vs_flexible_moisture_stability` | `samples_hard_beans_vs_soft_nylon_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Soaking in water for hours, the left sample is hard dried beans and the right sample is soft nylon.

**Context2:** Soaking in water for hours, the left sample is soft nylon and the right sample is hard dried beans.

**Target1:** The left sample expands.

**Target2:** The right sample expands.

Review: 19w / 19w; 4w / 4w. Exact word-bag object swap contrasting hard dried beans vs soft nylon in water.

### DC15i (skill=`aging_and_curing_dissociation` | sub=`stiff_organic_solids_vs_flexible_moisture_stability` | `sheet_thick_cardboard_vs_thin_tarp` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC15a` | parent=`DC15a`)

**Context1:** Leo sets a thick cardboard sheet on a damp porch for days.

**Context2:** Leo sets a thin vinyl tarp sheet on a damp porch for days.

**Target1:** The sheet curls out of flat.

**Target2:** The sheet lies smooth and flat.

Review: 12w / 13w; 6w / 6w. Matched synonym-predicate twin of `DC15a` replacing `leaves` with `sets`.

### DC15j (skill=`aging_and_curing_dissociation` | sub=`stiff_organic_solids_vs_flexible_moisture_stability` | `strip_stiff_oak_vs_flexible_silicone` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC15b` | parent=`DC15b`)

**Context1:** Nora leaves a stiff oak wood strip in damp shed air for weeks.

**Context2:** Nora leaves a flexible silicone strip in damp shed air for weeks.

**Target1:** The strip does not keep straight.

**Target2:** The strip does not warp out.

Review: 13w / 12w; 6w / 6w. Matched negated-target twin of `DC15b` with zero negation words in either context.

### DC15k (skill=`aging_and_curing_dissociation` | sub=`stiff_organic_solids_vs_flexible_moisture_stability` | `panel_thick_plywood_vs_thin_fiberglass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DC15c` | parent=`DC15c`)

**Context1:** A carpenter left a thick plywood panel in damp air for weeks.

**Context2:** A carpenter left a thin fiberglass panel in damp air for weeks.

**Target1:** The panel bowed unevenly.

**Target2:** The panel stayed straight.

Review: 12w / 12w; 4w / 4w. Matched past-tense twin of `DC15c`.

### DC16a (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `bolts_shine_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`DC16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`DC16b`)

**Context1:** Sitting in rain for weeks, the left bolt is dull iron and the right bolt is shiny ceramic.

**Context2:** Sitting in rain for weeks, the right bolt is dull iron and the left bolt is shiny ceramic.

**Target1:** The left bolt turns rusty.

**Target2:** The right bolt turns rusty.

Review: 18w / 18w; 5w / 5w. Grid `DC16` aligned cell (`dull` paired with rusting iron, `shiny` with ceramic), correct entity first; parent for `DC16i`.

### DC16b (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `bolts_shine_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`DC16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`DC16a`)

**Context1:** Sitting in rain for weeks, the left bolt is shiny iron and the right bolt is dull ceramic.

**Context2:** Sitting in rain for weeks, the right bolt is shiny iron and the left bolt is dull ceramic.

**Target1:** The left bolt turns rusty.

**Target2:** The right bolt turns rusty.

Review: 18w / 18w; 5w / 5w. Grid `DC16` conflicting cell (`shiny` paired with rusting iron, `dull` with ceramic), correct entity first; parent for `DC16j`.

### DC16c (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `hinge_shiny_steel_vs_dull_stainless` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Maya leaves a shiny steel hinge in steady rain for weeks.

**Context2:** Maya leaves a dull stainless steel hinge in steady rain for weeks.

**Target1:** The hinge forms flaky rust.

**Target2:** The hinge stays clean.

Review: 11w / 12w; 5w / 4w. Conflicting shine cue contrasting shiny steel vs dull stainless steel hinge; parent for `DC16k`.

### DC16d (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `strip_shiny_copper_vs_dull_marble` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Owen leaves a shiny copper strip in coastal mist for months.

**Context2:** Owen leaves a dull marble strip in coastal mist for months.

**Target1:** The strip builds green patina.

**Target2:** The strip keeps clean.

Review: 11w / 11w; 5w / 4w. Conflicting shine cue contrasting shiny copper vs dull marble strip.

### DC16e (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `ring_shiny_brass_vs_dull_terracotta` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A worker leaves a shiny brass ring in damp air for weeks.

**Context2:** A worker leaves a dull terracotta ring in damp air for weeks.

**Target1:** The ring darkens dull.

**Target2:** The ring remains unchanged.

Review: 12w / 12w; 4w / 4w. Conflicting shine cue contrasting shiny brass vs dull terracotta ring.

### DC16f (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `rod_shiny_cast_iron_vs_dull_quartz` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Kate leaves a shiny cast iron rod in wet grass for weeks.

**Context2:** Kate leaves a dull quartz rod in wet grass for weeks.

**Target1:** The rod crusts with rust.

**Target2:** The rod sits smooth.

Review: 12w / 11w; 5w / 4w. Conflicting shine cue contrasting shiny cast iron vs dull quartz rod.

### DC16g (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `disc_shiny_silver_vs_dull_titanium` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Ben leaves a shiny silver disc in damp air for months.

**Context2:** Ben leaves a dull titanium disc in damp air for months.

**Target1:** The disc tarnishes dark.

**Target2:** The disc holds bright sheen.

Review: 11w / 11w; 4w / 5w. Conflicting shine cue contrasting shiny silver vs dull titanium disc.

### DC16h (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `chains_shiny_steel_vs_dull_tin_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Out in rain for weeks, the left chain is shiny steel and the right chain is dull tin.

**Context2:** Out in rain for weeks, the left chain is dull tin and the right chain is shiny steel.

**Target1:** The left chain rusts.

**Target2:** The right chain rusts.

Review: 18w / 18w; 4w / 4w. Exact word-bag object swap contrasting shiny steel vs dull tin chain; parent for converse `DC16l`.

### DC16i (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `bolts_shine_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | supplement=`grid` | grid=`DC16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`DC16a` | parent=`DC16a`)

**Context1:** Sitting in rain for weeks, the right bolt is shiny ceramic and the left bolt is dull iron.

**Context2:** Sitting in rain for weeks, the left bolt is shiny ceramic and the right bolt is dull iron.

**Target1:** The left bolt turns rusty.

**Target2:** The right bolt turns rusty.

Review: 18w / 18w; 5w / 5w. Grid `DC16` aligned cell, correct entity second.

### DC16j (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `bolts_shine_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | supplement=`grid` | grid=`DC16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`DC16b` | parent=`DC16b`)

**Context1:** Sitting in rain for weeks, the right bolt is dull ceramic and the left bolt is shiny iron.

**Context2:** Sitting in rain for weeks, the left bolt is dull ceramic and the right bolt is shiny iron.

**Target1:** The left bolt turns rusty.

**Target2:** The right bolt turns rusty.

Review: 18w / 18w; 5w / 5w. Grid `DC16` conflicting cell, correct entity second.

### DC16k (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `hinge_shiny_steel_vs_dull_stainless` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC16c` | parent=`DC16c`)

**Context1:** Maya leaves a shiny steel hinge in steady rain for weeks.

**Context2:** Maya leaves a dull stainless steel hinge in steady rain for weeks.

**Target1:** The hinge builds rough rust.

**Target2:** The hinge remains clean.

Review: 11w / 12w; 5w / 4w. Matched target-synonym twin of `DC16c` holding contexts fixed.

### DC16l (skill=`aging_and_curing_dissociation` | sub=`surface_shine_vs_corrosion_and_tarnish` | `chains_shiny_steel_vs_dull_tin_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DC16h` | parent=`DC16h`)

**Context1:** Out in rain for weeks, the left chain is shiny steel and the right chain is dull tin.

**Context2:** Out in rain for weeks, the left chain is dull tin and the right chain is shiny steel.

**Target1:** The right chain stays clean.

**Target2:** The left chain stays clean.

Review: 18w / 18w; 5w / 5w. Matched converse-polarity twin of `DC16h` querying the clean chain.

## Family: `combustion_charring_and_fire_resistance` (128 scenes, 182 pairs)

### CF01a (skill=`flammable_vs_fireproof_solids` | sub=`direct_flame_flammable_vs_fireproof_solids` | `match_paper_vs_aluminum_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Maya touches a lit match to a dry strip of paper.

**Context2:** Maya touches a lit match to a strip of aluminum foil.

**Target1:** The strip catches fire quickly.

**Target2:** The strip stays unburned.

Review: 11w / 11w; 5w / 4w. Lit-match contrast between dry paper vs aluminum foil; parent for passive `CF01j`.

### CF01b (skill=`flammable_vs_fireproof_solids` | sub=`direct_flame_flammable_vs_fireproof_solids` | `coals_pine_wood_vs_brick` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/9, T:4/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen lays a dry block of pine wood onto glowing coals.

**Context2:** Owen lays a block of brick onto glowing coals.

**Target1:** The block burns steadily.

**Target2:** The block remains intact.

Review: 11w / 9w; 4w / 4w. Glowing-coals contrast between dry pine wood vs brick; parent for `CF01k`.

### CF01c (skill=`flammable_vs_fireproof_solids` | sub=`direct_flame_flammable_vs_fireproof_solids` | `torch_plywood_vs_stainless_steel` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A welder aims a lit torch at a plywood panel.

**Context2:** A welder aims a lit torch at a stainless steel panel.

**Target1:** The panel chars black.

**Target2:** The panel holds solid.

Review: 10w / 11w; 4w / 4w. Torch contrast between plywood vs stainless steel panel.

### CF01d (skill=`flammable_vs_fireproof_solids` | sub=`direct_flame_flammable_vs_fireproof_solids` | `lighter_burlap_vs_porcelain` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:4/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mia holds a lit lighter under a burlap coaster.

**Context2:** Mia holds a lit lighter under a porcelain coaster.

**Target1:** The coaster flares up.

**Target2:** The coaster sits unharmed.

Review: 9w / 9w; 4w / 4w. Lighter contrast between burlap vs porcelain coaster.

### CF01e (skill=`flammable_vs_fireproof_solids` | sub=`direct_flame_flammable_vs_fireproof_solids` | `burner_cardboard_vs_cast_iron` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Omar sets a cardboard lid onto a lit gas burner.

**Context2:** Omar sets a cast iron lid onto a lit gas burner.

**Target1:** The lid smokes and flames.

**Target2:** The lid endures unburned.

Review: 10w / 11w; 5w / 4w. Gas-burner contrast between cardboard vs cast iron lid.

### CF01f (skill=`flammable_vs_fireproof_solids` | sub=`direct_flame_flammable_vs_fireproof_solids` | `candle_cotton_cloth_vs_marble` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora holds a burning candle against a cotton cloth trivet.

**Context2:** Nora holds a burning candle against a marble trivet.

**Target1:** The trivet ignites fast.

**Target2:** The trivet resists fire.

Review: 10w / 9w; 4w / 4w. Candle contrast between cotton cloth vs marble trivet.

### CF01g (skill=`flammable_vs_fireproof_solids` | sub=`direct_flame_flammable_vs_fireproof_solids` | `fireplace_bamboo_vs_quartz` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Eli sets a dry bamboo rod into a crackling fireplace.

**Context2:** Eli sets a quartz rod into a crackling fireplace.

**Target1:** The rod turns to embers.

**Target2:** The rod keeps solid form.

Review: 10w / 9w; 5w / 5w. Fireplace contrast between dry bamboo vs quartz rod.

### CF01h (skill=`flammable_vs_fireproof_solids` | sub=`direct_flame_flammable_vs_fireproof_solids` | `candle_linen_vs_fiberglass_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/4 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Held equally over a burning candle, the left cloth is linen and the right cloth is fiberglass.

**Context2:** Held equally over a burning candle, the left cloth is fiberglass and the right cloth is linen.

**Target1:** The left cloth blazes.

**Target2:** The right cloth blazes.

Review: 17w / 17w; 4w / 4w. Exact word-bag object swap contrasting linen vs fiberglass cloth; parent for `CF01i`.

### CF01i (skill=`flammable_vs_fireproof_solids` | sub=`direct_flame_flammable_vs_fireproof_solids` | `candle_linen_vs_fiberglass_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:4/4 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`CF01h` | parent=`CF01h`)

**Context1:** Held equally over a burning candle, the right cloth is fiberglass and the left cloth is linen.

**Context2:** Held equally over a burning candle, the right cloth is linen and the left cloth is fiberglass.

**Target1:** The left cloth blazes.

**Target2:** The right cloth blazes.

Review: 17w / 17w; 4w / 4w. Strict mention-order twin of `CF01h`, preserving every word while naming fiberglass first.

### CF01j (skill=`flammable_vs_fireproof_solids` | sub=`direct_flame_flammable_vs_fireproof_solids` | `match_paper_vs_aluminum_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/4 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`CF01a` | parent=`CF01a`)

**Context1:** A dry strip of paper is touched with a lit match by Maya.

**Context2:** A strip of aluminum foil is touched with a lit match by Maya.

**Target1:** The strip catches fire quickly.

**Target2:** The strip stays unburned.

Review: 13w / 13w; 5w / 4w. Matched passive-voice twin of `CF01a`.

### CF01k (skill=`flammable_vs_fireproof_solids` | sub=`direct_flame_flammable_vs_fireproof_solids` | `coals_pine_wood_vs_brick` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/9, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`CF01b` | parent=`CF01b`)

**Context1:** Owen lays a dry block of pine wood onto glowing coals.

**Context2:** Owen lays a block of brick onto glowing coals.

**Target1:** The block catches steady flame.

**Target2:** The block stays whole.

Review: 11w / 9w; 5w / 4w. Matched target-synonym twin of `CF01b` holding contexts fixed.

### CF02a (skill=`flammable_vs_fireproof_solids` | sub=`sparks_focused_sun_and_radiant_heat_ignition` | `sparks_sawdust_vs_concrete` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A grinder throws hot sparks onto dry sawdust on the floor.

**Context2:** A grinder throws hot sparks onto dry concrete on the floor.

**Target1:** The spot catches fire.

**Target2:** The spot stays unburned.

Review: 11w / 11w; 4w / 4w. Grinder-sparks contrast between dry sawdust vs dry concrete; parent for `CF02i`.

### CF02b (skill=`flammable_vs_fireproof_solids` | sub=`sparks_focused_sun_and_radiant_heat_ignition` | `lens_paper_vs_slate` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya focuses bright sunlight through a lens onto a dry paper square.

**Context2:** Maya focuses bright sunlight through a lens onto a slate square.

**Target1:** The square smokes and ignites.

**Target2:** The square remains unburned.

Review: 12w / 11w; 5w / 4w. Focused-sunlight contrast between dry paper vs slate square; zero context negation, parent for `CF02j`.

### CF02c (skill=`flammable_vs_fireproof_solids` | sub=`sparks_focused_sun_and_radiant_heat_ignition` | `flint_cotton_ball_vs_gravel` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/9, T:4/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo strikes flint sparks onto a dry cotton ball by camp.

**Context2:** Leo strikes flint sparks onto dry gravel by camp.

**Target1:** The pile flares up.

**Target2:** The pile sits untouched.

Review: 11w / 9w; 4w / 4w. Flint-spark contrast between dry cotton ball vs dry gravel.

### CF02d (skill=`flammable_vs_fireproof_solids` | sub=`sparks_focused_sun_and_radiant_heat_ignition` | `toaster_coil_towel_vs_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Kate drops a dry paper towel scrap onto a glowing toaster coil.

**Context2:** Kate drops an aluminum foil scrap onto a glowing toaster coil.

**Target1:** The scrap chars black.

**Target2:** The scrap holds intact.

Review: 12w / 11w; 4w / 4w. Toaster-coil contrast between dry paper towel vs aluminum foil scrap.

### CF02e (skill=`flammable_vs_fireproof_solids` | sub=`sparks_focused_sun_and_radiant_heat_ignition` | `exhaust_straw_vs_brick` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** A bundle of dry straw rests against a hot exhaust pipe.

**Context2:** A chunk of brick rests against a hot exhaust pipe.

**Target1:** The load smolders and burns.

**Target2:** The load endures intact.

Review: 11w / 10w; 5w / 4w. Hot-exhaust-pipe contrast between dry straw vs brick.

### CF02f (skill=`flammable_vs_fireproof_solids` | sub=`sparks_focused_sun_and_radiant_heat_ignition` | `heater_coil_linen_vs_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A dry linen mat rests against a glowing heater coil.

**Context2:** A ceramic mat rests against a glowing heater coil.

**Target1:** The mat scorches quickly.

**Target2:** The mat resists heat.

Review: 10w / 9w; 4w / 4w. Heater-coil contrast between dry linen vs ceramic mat.

### CF02g (skill=`flammable_vs_fireproof_solids` | sub=`sparks_focused_sun_and_radiant_heat_ignition` | `welding_cardboard_vs_steel` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Welding sparks shower onto a dry cardboard sheet on a bench.

**Context2:** Welding sparks shower onto a steel sheet on a bench.

**Target1:** The sheet turns to flame.

**Target2:** The sheet keeps clean.

Review: 11w / 10w; 5w / 4w. Welding-sparks contrast between dry cardboard vs steel sheet.

### CF02h (skill=`flammable_vs_fireproof_solids` | sub=`sparks_focused_sun_and_radiant_heat_ignition` | `sunbeam_cork_vs_marble_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/4 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under a focused sunbeam, the left coaster is dry cork and the right coaster is marble.

**Context2:** Under a focused sunbeam, the left coaster is marble and the right coaster is dry cork.

**Target1:** The left coaster blackens.

**Target2:** The right coaster blackens.

Review: 16w / 16w; 4w / 4w. Exact word-bag object swap contrasting dry cork vs marble under focused sun; parent for converse `CF02k`.

### CF02i (skill=`flammable_vs_fireproof_solids` | sub=`sparks_focused_sun_and_radiant_heat_ignition` | `sparks_sawdust_vs_concrete` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`CF02a` | parent=`CF02a`)

**Context1:** A grinder sends hot sparks onto dry sawdust on the floor.

**Context2:** A grinder sends hot sparks onto dry concrete on the floor.

**Target1:** The spot catches fire.

**Target2:** The spot stays unburned.

Review: 11w / 11w; 4w / 4w. Matched synonym-predicate twin of `CF02a` replacing `throws` with `sends`.

### CF02j (skill=`flammable_vs_fireproof_solids` | sub=`sparks_focused_sun_and_radiant_heat_ignition` | `lens_paper_vs_slate` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`CF02b` | parent=`CF02b`)

**Context1:** Maya focuses bright sunlight through a lens onto a dry paper square.

**Context2:** Maya focuses bright sunlight through a lens onto a slate square.

**Target1:** The square does not stay unburned.

**Target2:** The square does not catch flame.

Review: 12w / 11w; 6w / 6w. Matched negated-target twin of `CF02b` with zero negation words in either context.

### CF02k (skill=`flammable_vs_fireproof_solids` | sub=`sparks_focused_sun_and_radiant_heat_ignition` | `sunbeam_cork_vs_marble_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`CF02h` | parent=`CF02h`)

**Context1:** Under a focused sunbeam, the left coaster is dry cork and the right coaster is marble.

**Context2:** Under a focused sunbeam, the left coaster is marble and the right coaster is dry cork.

**Target1:** The right coaster stays clean.

**Target2:** The left coaster stays clean.

Review: 16w / 16w; 5w / 5w. Matched converse-polarity twin of `CF02h` querying the unburned marble coaster.

### CF03a (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `match_pine_shavings_vs_log` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Leo holds a single lit match under dry pine wood shavings.

**Context2:** Leo holds a single lit match under a thick pine wood log.

**Target1:** The wood catches flame fast.

**Target2:** The wood only scorches slightly.

Review: 11w / 12w; 5w / 5w. Kindling-fineness contrast between pine wood shavings vs thick log; parent for `CF03i`.

### CF03b (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `sunbeam_shredded_vs_block_paper` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/11, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Nora aims a focused sunbeam at loose shredded paper.

**Context2:** Nora aims a focused sunbeam at a thick solid paper block.

**Target1:** The paper ignites quickly.

**Target2:** The paper stays unlit.

Review: 9w / 11w; 4w / 4w. Focused-sunbeam contrast between loose shredded paper vs thick solid paper block; zero context negation, parent for `CF03j`.

### CF03c (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `flint_oak_splinters_vs_beam` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A worker strikes flint sparks onto thin oak wood splinters.

**Context2:** A worker strikes flint sparks onto a thick oak wood beam.

**Target1:** The wood flares bright.

**Target2:** The wood remains unlit.

Review: 10w / 11w; 4w / 4w. Flint-spark contrast between thin oak wood splinters vs thick beam; parent for past-tense `CF03k`.

### CF03d (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `lighter_loose_straw_vs_charcoal_block` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Jude briefly holds a lit lighter to loose dry straw.

**Context2:** Jude briefly holds a lit lighter to a dense charcoal block.

**Target1:** The fuel blazes immediately.

**Target2:** The fuel sits unlit.

Review: 10w / 11w; 4w / 4w. Brief-lighter contrast between loose dry straw vs dense charcoal block.

### CF03e (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `firepit_oak_wood_vs_granite_ash` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** An oak wood block sits inside hot firepit coals all evening.

**Context2:** A granite block sits inside hot firepit coals all evening.

**Target1:** The block crumbles into ash.

**Target2:** The block keeps solid weight.

Review: 11w / 10w; 5w / 5w. Firepit ash-consumption contrast between oak wood vs granite block.

### CF03f (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `fireplace_cardboard_vs_terracotta_ash` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A dry cardboard tray rests in a blazing fireplace for minutes.

**Context2:** A terracotta tray rests in a blazing fireplace for minutes.

**Target1:** The tray burns away to ash.

**Target2:** The tray holds full mass.

Review: 11w / 10w; 6w / 5w. Fireplace ash-consumption contrast between cardboard vs terracotta tray.

### CF03g (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `stove_cork_vs_titanium_ash` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ben leaves a dry cork disc inside a roaring stove until dark.

**Context2:** Ben leaves a titanium disc inside a roaring stove until dark.

**Target1:** The disc vanishes into smoke.

**Target2:** The disc endures solid.

Review: 12w / 11w; 5w / 4w. Roaring-stove contrast between dry cork vs titanium disc.

### CF03h (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `paper_shredded_vs_solid_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`binding_control` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Touched by one match, the left stack is shredded paper and the right stack is solid thick paper.

**Context2:** Touched by one match, the left stack is solid thick paper and the right stack is shredded paper.

**Target1:** The left stack kindles.

**Target2:** The right stack kindles.

Review: 18w / 18w; 4w / 4w. Exact word-bag object swap contrasting shredded vs solid thick paper; parent for converse `CF03l`.

### CF03i (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `match_pine_shavings_vs_log` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`CF03a` | parent=`CF03a`)

**Context1:** Leo sets a single lit match under dry pine wood shavings.

**Context2:** Leo sets a single lit match under a thick pine wood log.

**Target1:** The wood catches flame fast.

**Target2:** The wood only scorches slightly.

Review: 11w / 12w; 5w / 5w. Matched synonym-predicate twin of `CF03a` replacing `holds` with `sets`.

### CF03j (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `sunbeam_shredded_vs_block_paper` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`CF03b` | parent=`CF03b`)

**Context1:** Nora aims a focused sunbeam at loose shredded paper.

**Context2:** Nora aims a focused sunbeam at a thick solid paper block.

**Target1:** The paper does not stay unlit.

**Target2:** The paper does not catch fire.

Review: 9w / 11w; 6w / 6w. Matched negated-target twin of `CF03b` with zero negation words in either context.

### CF03k (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `flint_oak_splinters_vs_beam` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:4/4 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`CF03c` | parent=`CF03c`)

**Context1:** A worker struck flint sparks onto thin oak wood splinters.

**Context2:** A worker struck flint sparks onto a thick oak wood beam.

**Target1:** The wood flared bright.

**Target2:** The wood remained unlit.

Review: 10w / 11w; 4w / 4w. Matched past-tense twin of `CF03c`.

### CF03l (skill=`flammable_vs_fireproof_solids` | sub=`kindling_fineness_and_ash_consumption` | `paper_shredded_vs_solid_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`CF03h` | parent=`CF03h`)

**Context1:** Touched by one match, the left stack is shredded paper and the right stack is solid thick paper.

**Context2:** Touched by one match, the left stack is solid thick paper and the right stack is shredded paper.

**Target1:** The right stack stays unlit.

**Target2:** The left stack stays unlit.

Review: 18w / 18w; 5w / 5w. Matched converse-polarity twin of `CF03h` querying the unlit thick paper.

### CF04a (skill=`flammable_vs_fireproof_solids` | sub=`reverse_solid_combustion_diagnosis` | `coals_wood_vs_granite_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/14, T:6/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Resting in hot firepit coals for an hour, a block burns down to gray ash.

**Context2:** Resting in hot firepit coals for an hour, a block stays solid and intact.

**Target1:** The block consists of oak wood.

**Target2:** The block consists of granite.

Review: 15w / 14w; 6w / 5w. Reverse firepit-ash diagnosis contrasting oak wood vs granite; parent for `CF04j`.

### CF04b (skill=`flammable_vs_fireproof_solids` | sub=`reverse_solid_combustion_diagnosis` | `match_shavings_vs_timber_reverse` | design=`outcome_swap__form_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Touched by one match, dry pine wood lights up right away.

**Context2:** Touched by one match, dry pine wood only scorches at one spot.

**Target1:** The match touches thin shavings.

**Target2:** The match touches thick timber.

Review: 11w / 12w; 5w / 5w. Reverse kindling-fineness diagnosis contrasting thin shavings vs thick timber; parent for past-tense `CF04k`.

### CF04c (skill=`flammable_vs_fireproof_solids` | sub=`reverse_solid_combustion_diagnosis` | `sparks_sawdust_vs_concrete_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Hit by hot grinder sparks, dry material on the shop floor bursts into fire.

**Context2:** Hit by hot grinder sparks, dry material on the shop floor stays unburned.

**Target1:** The floor holds dry sawdust.

**Target2:** The floor holds concrete.

Review: 14w / 13w; 5w / 4w. Reverse grinder-sparks diagnosis contrasting dry sawdust vs concrete.

### CF04d (skill=`flammable_vs_fireproof_solids` | sub=`reverse_solid_combustion_diagnosis` | `lens_paper_vs_slate_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/4 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under sunlight focused through a lens, a flat square smokes and chars.

**Context2:** Under sunlight focused through a lens, a flat square stays cool and unburned.

**Target1:** The square uses dry paper.

**Target2:** The square uses slate.

Review: 12w / 13w; 5w / 4w. Reverse focused-lens diagnosis contrasting dry paper vs slate.

### CF04e (skill=`flammable_vs_fireproof_solids` | sub=`reverse_solid_combustion_diagnosis` | `coil_linen_vs_fiberglass_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Touching a glowing heater coil, a thin woven cloth catches fire quickly.

**Context2:** Touching a glowing heater coil, a thin woven cloth stays unburned intact.

**Target1:** The coil meets dry linen.

**Target2:** The coil meets fiberglass.

Review: 12w / 12w; 5w / 4w. Reverse heater-coil diagnosis contrasting dry linen vs fiberglass.

### CF04f (skill=`flammable_vs_fireproof_solids` | sub=`reverse_solid_combustion_diagnosis` | `flint_flammable_vs_fireproof_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Hit by a flint spark, a dry sample bursts into fire.

**Context2:** Hit by a flint spark, a dry sample remains completely unburned.

**Target1:** The solid ignites easily.

**Target2:** The solid resists fire.

Review: 11w / 11w; 4w / 4w. Reverse flint-spark flammability property diagnosis for an anonymous solid.

### CF04g (skill=`flammable_vs_fireproof_solids` | sub=`reverse_solid_combustion_diagnosis` | `exhaust_straw_vs_brick_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:5/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Pressed against a hot exhaust pipe, dry material smolders and smokes.

**Context2:** Pressed against a hot exhaust pipe, dry material stays solid and unharmed.

**Target1:** The pipe contacts dry straw.

**Target2:** The pipe contacts brick.

Review: 11w / 12w; 5w / 4w. Reverse hot-exhaust diagnosis contrasting dry straw vs brick.

### CF04h (skill=`flammable_vs_fireproof_solids` | sub=`reverse_solid_combustion_diagnosis` | `candle_burlap_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Held equally over a burning candle, the left mat catches fire and the right mat stays unburned.

**Context2:** Held equally over a burning candle, the left mat stays unburned and the right mat catches fire.

**Target1:** The left mat is burlap.

**Target2:** The right mat is burlap.

Review: 17w / 17w; 5w / 5w. Exact word-bag object swap diagnosing which mat is burlap; parent for `CF04i`.

### CF04i (skill=`flammable_vs_fireproof_solids` | sub=`reverse_solid_combustion_diagnosis` | `candle_burlap_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`CF04h` | parent=`CF04h`)

**Context1:** Held equally over a burning candle, the right mat stays unburned and the left mat catches fire.

**Context2:** Held equally over a burning candle, the right mat catches fire and the left mat stays unburned.

**Target1:** The left mat is burlap.

**Target2:** The right mat is burlap.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `CF04h`, preserving every word while naming the unburned mat first.

### CF04j (skill=`flammable_vs_fireproof_solids` | sub=`reverse_solid_combustion_diagnosis` | `coals_wood_vs_granite_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/14, T:7/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`CF04a` | parent=`CF04a`)

**Context1:** Resting in hot firepit coals for an hour, a block burns down to gray ash.

**Context2:** Resting in hot firepit coals for an hour, a block stays solid and intact.

**Target1:** The block is made of oak wood.

**Target2:** The block is made of granite.

Review: 15w / 14w; 7w / 6w. Matched target-synonym twin of `CF04a` holding contexts fixed.

### CF04k (skill=`flammable_vs_fireproof_solids` | sub=`reverse_solid_combustion_diagnosis` | `match_shavings_vs_timber_reverse` | design=`outcome_swap__form_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/12, T:5/5 | control=`tense` | tense=`past` | setting=`playground_sport` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`CF04b` | parent=`CF04b`)

**Context1:** Touched by one match, dry pine wood lit up right away.

**Context2:** Touched by one match, dry pine wood only scorched at one spot.

**Target1:** The match touched thin shavings.

**Target2:** The match touched thick timber.

Review: 11w / 12w; 5w / 5w. Matched past-tense twin of `CF04b`.

### CF05a (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`volatile_flammable_liquids_vs_nonflammable_liquids` | `dish_alcohol_vs_water_spark` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A spark lands inside an open dish of rubbing alcohol.

**Context2:** A spark lands inside an open dish of water.

**Target1:** The dish bursts into fire.

**Target2:** The dish snuffs the spark.

Review: 10w / 9w; 5w / 5w. Bench-spark contrast between rubbing alcohol vs water; parent for passive `CF05j`.

### CF05b (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`volatile_flammable_liquids_vs_nonflammable_liquids` | `bowl_lighter_fluid_vs_juice_match` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Owen drops a lit match into a shallow bowl of lighter fluid.

**Context2:** Owen drops a lit match into a shallow bowl of apple juice.

**Target1:** The bowl flares up fast.

**Target2:** The bowl douses the match.

Review: 12w / 12w; 5w / 5w. Match-ignition contrast between lighter fluid vs apple juice; parent for `CF05k`.

### CF05c (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`volatile_flammable_liquids_vs_nonflammable_liquids` | `cup_turpentine_vs_milk_striker` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Nora brings a striker spark near a shallow cup of turpentine.

**Context2:** Nora brings a striker spark near a shallow cup of milk.

**Target1:** The cup catches fire quickly.

**Target2:** The cup stays dark.

Review: 11w / 11w; 5w / 4w. Striker-spark contrast between turpentine vs milk.

### CF05d (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`volatile_flammable_liquids_vs_nonflammable_liquids` | `spill_gasoline_vs_muddy_water` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A mechanic drops a hot spark onto a spill of gasoline.

**Context2:** A mechanic drops a hot spark onto a spill of muddy water.

**Target1:** The spill flashes bright.

**Target2:** The spill remains unlit.

Review: 11w / 12w; 4w / 4w. Hot-spark spill contrast between gasoline vs muddy water.

### CF05e (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`volatile_flammable_liquids_vs_nonflammable_liquids` | `tray_thinner_vs_honey_spark` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A painter drops a spark onto a tray of paint thinner.

**Context2:** A painter drops a spark onto a tray of honey.

**Target1:** The tray blazes immediately.

**Target2:** The tray sits unburned.

Review: 11w / 10w; 4w / 4w. Spark-tray contrast between paint thinner vs honey.

### CF05f (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`volatile_flammable_liquids_vs_nonflammable_liquids` | `tin_camping_fuel_vs_iced_tea` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Leo clicks a camp striker over a tin of camping fuel.

**Context2:** Leo clicks a camp striker over a tin of iced tea.

**Target1:** The tin lights right away.

**Target2:** The tin keeps dark.

Review: 11w / 11w; 5w / 4w. Camp-striker contrast between camping fuel vs iced tea.

### CF05g (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`volatile_flammable_liquids_vs_nonflammable_liquids` | `puddle_ethanol_vs_corn_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:4/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A spark falls onto a puddle of ethanol on a counter.

**Context2:** A spark falls onto a puddle of corn syrup on a counter.

**Target1:** The puddle burns steadily.

**Target2:** The puddle resists the spark.

Review: 11w / 12w; 4w / 5w. Counter-spill spark contrast between ethanol vs corn syrup.

### CF05h (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`volatile_flammable_liquids_vs_nonflammable_liquids` | `dishes_acetone_vs_vinegar_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/4 | tier=`binding_control` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Touched equally by a spark, the left dish holds acetone and the right dish holds vinegar.

**Context2:** Touched equally by a spark, the left dish holds vinegar and the right dish holds acetone.

**Target1:** The left dish ignites.

**Target2:** The right dish ignites.

Review: 16w / 16w; 4w / 4w. Exact word-bag object swap contrasting acetone vs vinegar; parent for `CF05i`.

### CF05i (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`volatile_flammable_liquids_vs_nonflammable_liquids` | `dishes_acetone_vs_vinegar_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:4/4 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF05h` | parent=`CF05h`)

**Context1:** Touched equally by a spark, the right dish holds vinegar and the left dish holds acetone.

**Context2:** Touched equally by a spark, the right dish holds acetone and the left dish holds vinegar.

**Target1:** The left dish ignites.

**Target2:** The right dish ignites.

Review: 16w / 16w; 4w / 4w. Strict mention-order twin of `CF05h`, preserving every word while naming vinegar first.

### CF05j (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`volatile_flammable_liquids_vs_nonflammable_liquids` | `dish_alcohol_vs_water_spark` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF05a` | parent=`CF05a`)

**Context1:** An open dish of rubbing alcohol is struck inside by a spark.

**Context2:** An open dish of water is struck inside by a spark.

**Target1:** The dish bursts into fire.

**Target2:** The dish snuffs the spark.

Review: 12w / 11w; 5w / 5w. Matched passive-voice twin of `CF05a`.

### CF05k (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`volatile_flammable_liquids_vs_nonflammable_liquids` | `bowl_lighter_fluid_vs_juice_match` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF05b` | parent=`CF05b`)

**Context1:** Owen drops a lit match into a shallow bowl of lighter fluid.

**Context2:** Owen drops a lit match into a shallow bowl of apple juice.

**Target1:** The bowl catches fire fast.

**Target2:** The bowl snuffs the match.

Review: 12w / 12w; 5w / 5w. Matched target-synonym twin of `CF05b` holding contexts fixed.

### CF06a (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`fuel_gases_vs_inert_nonflammable_gases` | `valve_propane_vs_nitrogen` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Maya opens a camp stove valve releasing propane past a clicking igniter.

**Context2:** Maya opens a camp stove valve releasing nitrogen past a clicking igniter.

**Target1:** The burner lights right away.

**Target2:** The burner stays unlit.

Review: 12w / 12w; 5w / 4w. Camp-stove igniter contrast between propane vs nitrogen; parent for `CF06i`.

### CF06b (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`fuel_gases_vs_inert_nonflammable_gases` | `tube_natural_gas_vs_helium` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** A spark clicks inside a glass tube holding natural gas and air.

**Context2:** A spark clicks inside a glass tube holding helium and air.

**Target1:** The gas flashes bright.

**Target2:** The gas remains dark.

Review: 12w / 11w; 4w / 4w. Glass-tube spark contrast between natural gas vs helium; zero context negation, parent for `CF06j`.

### CF06c (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`fuel_gases_vs_inert_nonflammable_gases` | `kitchen_burner_gas_vs_co2` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Eli clicks a kitchen stove igniter beside a jet of natural gas.

**Context2:** Eli clicks a kitchen stove igniter beside a jet of carbon dioxide.

**Target1:** The ring catches blue fire.

**Target2:** The ring sits completely cold.

Review: 12w / 12w; 5w / 5w. Kitchen-stove igniter contrast between natural gas vs carbon dioxide.

### CF06d (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`fuel_gases_vs_inert_nonflammable_gases` | `torch_butane_vs_nitrogen` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Kate triggers a pocket torch valve releasing butane past a striker.

**Context2:** Kate triggers a pocket torch valve releasing nitrogen past a striker.

**Target1:** The nozzle flares with fire.

**Target2:** The nozzle keeps unlit.

Review: 11w / 11w; 5w / 4w. Pocket-torch striker contrast between butane vs nitrogen.

### CF06e (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`fuel_gases_vs_inert_nonflammable_gases` | `pilot_propane_vs_water_vapor` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** A street cook vents propane past a glowing stove pilot.

**Context2:** A street cook vents water vapor past a glowing stove pilot.

**Target1:** The stove ignites quickly.

**Target2:** The stove holds dark.

Review: 10w / 11w; 4w / 4w. Stove-pilot contrast between propane vs water vapor.

### CF06f (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`fuel_gases_vs_inert_nonflammable_gases` | `canister_butane_vs_co2_spark` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Leo releases butane from a camp canister past a hot spark.

**Context2:** Leo releases carbon dioxide from a camp canister past a hot spark.

**Target1:** The jet bursts into fire.

**Target2:** The jet snuffs the spark.

Review: 11w / 12w; 5w / 5w. Camp-canister spark contrast between butane vs carbon dioxide.

### CF06g (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`fuel_gases_vs_inert_nonflammable_gases` | `welder_propane_vs_helium` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** A welder opens a torch valve feeding propane past a striker.

**Context2:** A welder opens a torch valve feeding helium past a striker.

**Target1:** The tip burns steadily.

**Target2:** The tip resists ignition.

Review: 11w / 11w; 4w / 4w. Welder-striker contrast between propane vs helium.

### CF06h (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`fuel_gases_vs_inert_nonflammable_gases` | `jets_propane_vs_nitrogen_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`binding_control` | setting=`playground_sport` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Sparked equally in air, the left jet vents propane and the right jet vents nitrogen.

**Context2:** Sparked equally in air, the left jet vents nitrogen and the right jet vents propane.

**Target1:** The left jet blazes.

**Target2:** The right jet blazes.

Review: 15w / 15w; 4w / 4w. Exact word-bag object swap contrasting propane vs nitrogen jets; parent for converse `CF06k`.

### CF06i (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`fuel_gases_vs_inert_nonflammable_gases` | `valve_propane_vs_nitrogen` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature` | matter_class=`gas` | material_evidence=`named_substance` | matched=`CF06a` | parent=`CF06a`)

**Context1:** Maya turns a camp stove valve releasing propane past a clicking igniter.

**Context2:** Maya turns a camp stove valve releasing nitrogen past a clicking igniter.

**Target1:** The burner lights right away.

**Target2:** The burner stays unlit.

Review: 12w / 12w; 5w / 4w. Matched synonym-predicate twin of `CF06a` replacing `opens` with `turns`.

### CF06j (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`fuel_gases_vs_inert_nonflammable_gases` | `tube_natural_gas_vs_helium` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`gas` | material_evidence=`named_substance` | matched=`CF06b` | parent=`CF06b`)

**Context1:** A spark clicks inside a glass tube holding natural gas and air.

**Context2:** A spark clicks inside a glass tube holding helium and air.

**Target1:** The gas does not stay dark.

**Target2:** The gas does not catch fire.

Review: 12w / 11w; 6w / 6w. Matched negated-target twin of `CF06b` with zero negation words in either context.

### CF06k (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`fuel_gases_vs_inert_nonflammable_gases` | `jets_propane_vs_nitrogen_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`gas` | material_evidence=`named_substance` | matched=`CF06h` | parent=`CF06h`)

**Context1:** Sparked equally in air, the left jet vents propane and the right jet vents nitrogen.

**Context2:** Sparked equally in air, the left jet vents nitrogen and the right jet vents propane.

**Target1:** The right jet stays dark.

**Target2:** The left jet stays dark.

Review: 15w / 15w; 5w / 5w. Matched converse-polarity twin of `CF06h` querying the nonburning nitrogen jet.

### CF07a (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `wick_lamp_oil_vs_water` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:4/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Owen touches a match to a lantern wick soaked in lamp oil.

**Context2:** Owen touches a match to a lantern wick soaked in water.

**Target1:** The wick burns steadily.

**Target2:** The wick sputters out.

Review: 12w / 11w; 4w / 4w. Lantern-wick contrast between lamp oil vs water; parent for `CF07i`.

### CF07b (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `skillet_cooking_oil_vs_broth` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Overheated until smoking, a skillet of cooking oil meets a burner spark.

**Context2:** Overheated until steaming, a skillet of clear broth meets a burner spark.

**Target1:** The skillet catches fire.

**Target2:** The skillet only boils.

Review: 12w / 12w; 4w / 4w. Overheated-skillet contrast between cooking oil vs clear broth; zero context negation, parent for `CF07j`.

### CF07c (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `cord_kerosene_vs_vinegar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A worker strikes a match against a cord soaked in kerosene.

**Context2:** A worker strikes a match against a cord soaked in vinegar.

**Target1:** The cord flares bright.

**Target2:** The cord stays unlit.

Review: 11w / 11w; 4w / 4w. Wick-cord contrast between kerosene vs vinegar; parent for past-tense `CF07k`.

### CF07d (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `pan_peanut_oil_vs_tomato_juice` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A cook heats peanut oil past smoking beside a lit stove burner.

**Context2:** A cook heats tomato juice until boiling beside a lit stove burner.

**Target1:** The pan ignites suddenly.

**Target2:** The pan steams harmlessly.

Review: 12w / 12w; 4w / 4w. Overheated-pan contrast between peanut oil vs tomato juice.

### CF07e (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `candle_wick_wax_vs_orange_juice` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:4/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mia lights a candle wick drawing melted candle wax upward.

**Context2:** Mia lights a candle wick drawing orange juice upward.

**Target1:** The wick glows brightly.

**Target2:** The wick dies immediately.

Review: 10w / 9w; 4w / 4w. Candle-wick contrast between melted candle wax vs orange juice.

### CF07f (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `bowl_wick_olive_oil_vs_milk` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Nora lights a cotton wick resting in a bowl of olive oil.

**Context2:** Nora lights a cotton wick resting in a bowl of milk.

**Target1:** The wick keeps lit.

**Target2:** The wick remains dark.

Review: 12w / 11w; 4w / 4w. Oil-lamp bowl contrast between olive oil vs milk.

### CF07g (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `wok_sesame_oil_vs_black_coffee` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A vendor overheats sesame oil in a wok near a gas pilot.

**Context2:** A vendor overheats black coffee in a wok near a gas pilot.

**Target1:** The wok bursts into fire.

**Target2:** The wok bubbles with steam.

Review: 12w / 12w; 5w / 5w. Overheated-wok contrast between sesame oil vs black coffee.

### CF07h (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `lamps_diesel_vs_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:4/4 | tier=`binding_control` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Lit equally on wicks, the left lamp holds diesel and the right lamp holds water.

**Context2:** Lit equally on wicks, the left lamp holds water and the right lamp holds diesel.

**Target1:** The left lamp shines.

**Target2:** The right lamp shines.

Review: 15w / 15w; 4w / 4w. Exact word-bag object swap contrasting diesel vs water on wicks; parent for converse `CF07l`.

### CF07i (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `wick_lamp_oil_vs_water` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF07a` | parent=`CF07a`)

**Context1:** Owen holds a match to a lantern wick soaked in lamp oil.

**Context2:** Owen holds a match to a lantern wick soaked in water.

**Target1:** The wick burns steadily.

**Target2:** The wick sputters out.

Review: 12w / 11w; 4w / 4w. Matched synonym-predicate twin of `CF07a` replacing `touches` with `holds`.

### CF07j (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `skillet_cooking_oil_vs_broth` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF07b` | parent=`CF07b`)

**Context1:** Overheated until smoking, a skillet of cooking oil meets a burner spark.

**Context2:** Overheated until steaming, a skillet of clear broth meets a burner spark.

**Target1:** The skillet does not just boil.

**Target2:** The skillet does not catch fire.

Review: 12w / 12w; 6w / 6w. Matched negated-target twin of `CF07b` with zero negation words in either context.

### CF07k (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `cord_kerosene_vs_vinegar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/4 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF07c` | parent=`CF07c`)

**Context1:** A worker struck a match against a cord soaked in kerosene.

**Context2:** A worker struck a match against a cord soaked in vinegar.

**Target1:** The cord flared bright.

**Target2:** The cord stayed unlit.

Review: 11w / 11w; 4w / 4w. Matched past-tense twin of `CF07c`.

### CF07l (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`wick_and_hot_pan_oil_burning_vs_nonburning_liquids` | `lamps_diesel_vs_water_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF07h` | parent=`CF07h`)

**Context1:** Lit equally on wicks, the left lamp holds diesel and the right lamp holds water.

**Context2:** Lit equally on wicks, the left lamp holds water and the right lamp holds diesel.

**Target1:** The right lamp stays unlit.

**Target2:** The left lamp stays unlit.

Review: 15w / 15w; 5w / 5w. Matched converse-polarity twin of `CF07h` querying the unlit water lamp.

### CF08a (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`reverse_fluid_and_gas_combustion_diagnosis` | `line_natural_gas_vs_co2_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Flowing past a clicking stove igniter, a gas lights into steady blue fire.

**Context2:** Flowing past a clicking stove igniter, a gas leaves the burner dark and unlit.

**Target1:** The line carries natural gas.

**Target2:** The line carries carbon dioxide.

Review: 13w / 14w; 5w / 5w. Reverse stove-line gas diagnosis contrasting natural gas vs carbon dioxide; parent for `CF08j`.

### CF08b (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`reverse_fluid_and_gas_combustion_diagnosis` | `lantern_lamp_oil_vs_water_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Soaked into a lantern wick and lit, a clear liquid burns steadily.

**Context2:** Soaked into a lantern wick and lit, a clear liquid douses the match.

**Target1:** The lantern holds lamp oil.

**Target2:** The lantern holds water.

Review: 12w / 13w; 5w / 4w. Reverse lantern-wick diagnosis contrasting lamp oil vs water; parent for past-tense `CF08k`.

### CF08c (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`reverse_fluid_and_gas_combustion_diagnosis` | `dish_alcohol_vs_vinegar_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:5/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Hit by a bench spark, clear liquid in an open dish bursts into fire.

**Context2:** Hit by a bench spark, clear liquid in an open dish snuffs the spark.

**Target1:** The dish contains rubbing alcohol.

**Target2:** The dish contains vinegar.

Review: 14w / 14w; 5w / 4w. Reverse open-dish spark diagnosis contrasting rubbing alcohol vs vinegar.

### CF08d (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`reverse_fluid_and_gas_combustion_diagnosis` | `tank_butane_vs_nitrogen_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/14, T:4/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Released from a pocket valve past a striker, a gas flares bright.

**Context2:** Released from a pocket valve past a striker, a gas leaves the striker dark.

**Target1:** The tank stores butane.

**Target2:** The tank stores nitrogen.

Review: 12w / 14w; 4w / 4w. Reverse pocket-tank gas diagnosis contrasting butane vs nitrogen.

### CF08e (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`reverse_fluid_and_gas_combustion_diagnosis` | `wok_sesame_oil_vs_broth_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Heated past smoking beside a gas burner, liquid in a wok catches fire.

**Context2:** Heated until boiling beside a gas burner, liquid in a wok only steams.

**Target1:** The wok cooks sesame oil.

**Target2:** The wok cooks clear broth.

Review: 13w / 13w; 5w / 5w. Reverse overheated-wok diagnosis contrasting sesame oil vs clear broth.

### CF08f (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`reverse_fluid_and_gas_combustion_diagnosis` | `tray_flammable_vs_nonflammable_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`anonymous_substance`)

**Context1:** Touched by a striker spark, a thin liquid in a tray flashes into fire.

**Context2:** Touched by a striker spark, a thin liquid in a tray snuffs the spark.

**Target1:** The liquid burns readily.

**Target2:** The liquid resists ignition.

Review: 14w / 14w; 4w / 4w. Reverse spark-ignition flammability diagnosis for an anonymous liquid.

### CF08g (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`reverse_fluid_and_gas_combustion_diagnosis` | `floor_mineral_spirits_vs_syrup_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Touched by a hot spark on the shop floor, a spill flares bright.

**Context2:** Touched by a hot spark on the shop floor, a spill sits unburned.

**Target1:** The spill consists of mineral spirits.

**Target2:** The spill consists of maple syrup.

Review: 13w / 13w; 6w / 6w. Reverse floor-spill spark diagnosis contrasting mineral spirits vs maple syrup.

### CF08h (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`reverse_fluid_and_gas_combustion_diagnosis` | `tubes_propane_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`gas` | material_evidence=`named_substance`)

**Context1:** Sparked equally in glass tubes, the left gas flashes bright and the right gas stays dark.

**Context2:** Sparked equally in glass tubes, the left gas stays dark and the right gas flashes bright.

**Target1:** The left gas is propane.

**Target2:** The right gas is propane.

Review: 16w / 16w; 5w / 5w. Exact word-bag object swap diagnosing which tube holds propane; parent for `CF08i`.

### CF08i (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`reverse_fluid_and_gas_combustion_diagnosis` | `tubes_propane_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`gas` | material_evidence=`named_substance` | matched=`CF08h` | parent=`CF08h`)

**Context1:** Sparked equally in glass tubes, the right gas stays dark and the left gas flashes bright.

**Context2:** Sparked equally in glass tubes, the right gas flashes bright and the left gas stays dark.

**Target1:** The left gas is propane.

**Target2:** The right gas is propane.

Review: 16w / 16w; 5w / 5w. Strict mention-order twin of `CF08h`, preserving every word while naming the dark gas first.

### CF08j (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`reverse_fluid_and_gas_combustion_diagnosis` | `line_natural_gas_vs_co2_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`gas` | material_evidence=`named_substance` | matched=`CF08a` | parent=`CF08a`)

**Context1:** Flowing past a clicking stove igniter, a gas lights into steady blue fire.

**Context2:** Flowing past a clicking stove igniter, a gas leaves the burner dark and unlit.

**Target1:** The line supplies natural gas.

**Target2:** The line supplies carbon dioxide.

Review: 13w / 14w; 5w / 5w. Matched target-synonym twin of `CF08a` holding contexts fixed.

### CF08k (skill=`combustible_vs_nonflammable_fluids_and_gases` | sub=`reverse_fluid_and_gas_combustion_diagnosis` | `lantern_lamp_oil_vs_water_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/13, T:5/4 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF08b` | parent=`CF08b`)

**Context1:** Soaked into a lantern wick and lit, a clear liquid burned steadily.

**Context2:** Soaked into a lantern wick and lit, a clear liquid doused the match.

**Target1:** The lantern held lamp oil.

**Target2:** The lantern held water.

Review: 12w / 13w; 5w / 4w. Matched past-tense twin of `CF08b`.

### CF09a (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`smothering_and_oxygen_cutoff` | `chamber_oxygen_cutoff_vs_supply` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`gas` | material_evidence=`anonymous_substance`)

**Context1:** Maya shuts off fresh oxygen to a burning candle in a chamber.

**Context2:** Maya supplies fresh oxygen to a burning candle in a chamber.

**Target1:** The candle goes out within seconds.

**Target2:** The candle burns steadily on.

Review: 12w / 11w; 6w / 5w. Direct oxygen-cutoff baseline; parent for passive `CF09j`.

### CF09b (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`smothering_and_oxygen_cutoff` | `jar_vs_mesh_candle_smother` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Nora lowers a tight glass jar upside down over a burning candle.

**Context2:** Nora lowers an open wire mesh hood upside down over a burning candle.

**Target1:** The candle fades within moments.

**Target2:** The candle glows steadily on.

Review: 12w / 13w; 5w / 5w. Inverted-glass vs wire-mesh smothering contrast; parent for `CF09k`.

### CF09c (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`smothering_and_oxygen_cutoff` | `skillet_steel_lid_vs_open` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Eli drops a tight steel lid onto burning cooking oil in a skillet.

**Context2:** Eli leaves burning cooking oil in a skillet open to kitchen air.

**Target1:** The fire stops within seconds.

**Target2:** The fire roars steadily on.

Review: 13w / 12w; 5w / 5w. Tight steel-lid vs open-air contrast over burning cooking oil.

### CF09d (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`smothering_and_oxygen_cutoff` | `wool_blanket_burlap_smother` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Ben presses a heavy wool blanket tightly over a burning burlap mat.

**Context2:** Ben holds a heavy wool blanket aside from a burning burlap mat.

**Target1:** The fire smothers within seconds.

**Target2:** The fire spreads on.

Review: 12w / 12w; 5w / 4w. Wool fire-blanket smothering contrast over a burning burlap mat.

### CF09e (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`smothering_and_oxygen_cutoff` | `sand_vs_twigs_campfire` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen dumps shovels of dry sand over burning pine wood camp logs.

**Context2:** Owen tosses handfuls of dry pine wood twigs onto burning camp logs.

**Target1:** The embers cool right away.

**Target2:** The embers flare right up.

Review: 12w / 12w; 5w / 5w. Campfire smothering contrast between dry sand vs dry pine wood twigs.

### CF09f (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`smothering_and_oxygen_cutoff` | `baking_soda_vs_sawdust_grease` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Kate pours baking soda thickly across a burning grease pan.

**Context2:** Kate pours dry sawdust thickly across a burning grease pan.

**Target1:** The pan darkens right away.

**Target2:** The pan blazes right up.

Review: 10w / 10w; 5w / 5w. Grease-pan smothering contrast between baking soda vs dry sawdust.

### CF09g (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`smothering_and_oxygen_cutoff` | `co2_vs_oxygen_splint_jar` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo lowers a glowing oak wood splint into a jar of carbon dioxide.

**Context2:** Leo lowers a glowing oak wood splint into a jar of oxygen.

**Target1:** The splint blacks out within seconds.

**Target2:** The splint bursts bright within seconds.

Review: 13w / 12w; 6w / 6w. Gas-jar contrast between carbon dioxide vs oxygen on a glowing oak wood splint.

### CF09h (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`smothering_and_oxygen_cutoff` | `pans_lid_vs_open_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Holding burning cooking oil, the left pan gets a tight steel lid and the right pan stays open.

**Context2:** Holding burning cooking oil, the left pan stays open and the right pan gets a tight steel lid.

**Target1:** The left fire dies out within seconds.

**Target2:** The right fire dies out within seconds.

Review: 18w / 18w; 7w / 7w. Exact word-bag object swap contrasting lid vs open air; parent for `CF09i`.

### CF09i (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`smothering_and_oxygen_cutoff` | `pans_lid_vs_open_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`CF09h` | parent=`CF09h`)

**Context1:** Holding burning cooking oil, the right pan stays open and the left pan gets a tight steel lid.

**Context2:** Holding burning cooking oil, the right pan gets a tight steel lid and the left pan stays open.

**Target1:** The left fire dies out within seconds.

**Target2:** The right fire dies out within seconds.

Review: 18w / 18w; 7w / 7w. Strict mention-order twin of `CF09h`, preserving every word while naming open pan first.

### CF09j (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`smothering_and_oxygen_cutoff` | `chamber_oxygen_cutoff_vs_supply` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/5 | control=`context_voice` | context_voice=`passive` | setting=`workshop_shipping` | matter_class=`gas` | material_evidence=`anonymous_substance` | matched=`CF09a` | parent=`CF09a`)

**Context1:** Fresh oxygen to a burning candle in a chamber is shut off by Maya.

**Context2:** Fresh oxygen to a burning candle in a chamber is supplied by Maya.

**Target1:** The candle goes out within seconds.

**Target2:** The candle burns steadily on.

Review: 14w / 13w; 6w / 5w. Matched passive-voice twin of `CF09a`.

### CF09k (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`smothering_and_oxygen_cutoff` | `jar_vs_mesh_candle_smother` | design=`form_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`CF09b` | parent=`CF09b`)

**Context1:** Nora lowers a tight glass jar upside down over a burning candle.

**Context2:** Nora lowers an open wire mesh hood upside down over a burning candle.

**Target1:** The candle extinguishes within moments.

**Target2:** The candle shines steadily on.

Review: 12w / 13w; 5w / 5w. Matched target-synonym twin of `CF09b` holding contexts fixed.

### CF10a (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`airflow_venting_and_ember_glow` | `grill_vent_open_vs_shut` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Maya opens the bottom air vent wide on a grill full of glowing charcoal.

**Context2:** Maya shuts the bottom air vent tight on a grill full of glowing charcoal.

**Target1:** The coals brighten over minutes.

**Target2:** The coals darken over minutes.

Review: 14w / 14w; 5w / 5w. Grill bottom-vent airflow contrast over glowing charcoal; parent for `CF10i`.

### CF10b (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`airflow_venting_and_ember_glow` | `bellows_pumping_vs_blocked_forge` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** A smith pumps bellows driving steady fresh air through dull forge charcoal.

**Context2:** A smith blocks the air intake starving fresh air to dull forge charcoal.

**Target1:** The charcoal glows hot within moments.

**Target2:** The charcoal cools gray within moments.

Review: 12w / 13w; 6w / 6w. Forge-bellows vs blocked-intake contrast; zero context negation, parent for `CF10j`.

### CF10c (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`airflow_venting_and_ember_glow` | `woodstove_draft_oak_logs` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Owen leaves a cabin woodstove draft lever wide open over smoldering oak wood.

**Context2:** Owen slides a cabin woodstove draft lever shut tight over smoldering oak wood.

**Target1:** The logs roar bright within minutes.

**Target2:** The logs die down within minutes.

Review: 13w / 13w; 6w / 6w. Woodstove draft-lever contrast over smoldering oak wood.

### CF10d (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`airflow_venting_and_ember_glow` | `fanning_campfire_vs_earth_cover` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Leo gently fans steady air across glowing pine wood campfire embers.

**Context2:** Leo packs damp earth thickly over glowing pine wood campfire embers.

**Target1:** The embers spark right up.

**Target2:** The embers fade right out.

Review: 11w / 11w; 5w / 5w. Gentle campfire fanning vs packed damp earth contrast.

### CF10e (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`airflow_venting_and_ember_glow` | `oxygen_vs_nitrogen_cotton_ember` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora drops a smoldering cotton cloth wad into pure oxygen.

**Context2:** Nora drops a smoldering cotton cloth wad into pure nitrogen.

**Target1:** The wad bursts into fire.

**Target2:** The wad goes cold quickly.

Review: 10w / 10w; 5w / 5w. Pure oxygen vs pure nitrogen contrast on smoldering cotton cloth.

### CF10f (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`airflow_venting_and_ember_glow` | `open_grate_vs_deep_ash_brazier` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** A street vendor lifts burning charcoal onto an airy wire mesh grate.

**Context2:** A street vendor buries burning charcoal deep under heavy loose ash.

**Target1:** The coals burn briskly over minutes.

**Target2:** The coals fizzle out over minutes.

Review: 12w / 11w; 6w / 6w. Elevated wire-mesh grate vs ash-burial contrast on burning charcoal.

### CF10g (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`airflow_venting_and_ember_glow` | `fireplace_flue_open_vs_closed` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Kate opens the chimney damper letting brisk draft feed burning oak wood.

**Context2:** Kate closes the chimney damper sealing the flue over burning oak wood.

**Target1:** The hearth leaps alive within moments.

**Target2:** The hearth chokes down within moments.

Review: 12w / 12w; 6w / 6w. Chimney-damper draft contrast over burning oak wood.

### CF10h (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`airflow_venting_and_ember_glow` | `grills_vent_open_vs_shut_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | tier=`binding_control` | setting=`playground_sport` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Holding glowing charcoal, the left grill keeps its vent open and the right grill keeps its vent shut.

**Context2:** Holding glowing charcoal, the left grill keeps its vent shut and the right grill keeps its vent open.

**Target1:** The left coals blaze bright over minutes.

**Target2:** The right coals blaze bright over minutes.

Review: 18w / 18w; 7w / 7w. Exact word-bag object swap contrasting open vs shut grill vents; parent for converse `CF10k`.

### CF10i (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`airflow_venting_and_ember_glow` | `grill_vent_open_vs_shut` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sport` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`CF10a` | parent=`CF10a`)

**Context1:** Maya widens the bottom air vent fully on a grill full of glowing charcoal.

**Context2:** Maya closes the bottom air vent tightly on a grill full of glowing charcoal.

**Target1:** The coals brighten over minutes.

**Target2:** The coals darken over minutes.

Review: 14w / 14w; 5w / 5w. Matched synonym-predicate twin of `CF10a` replacing `opens`/`shuts` with `widens`/`closes`.

### CF10j (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`airflow_venting_and_ember_glow` | `bellows_pumping_vs_blocked_forge` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`CF10b` | parent=`CF10b`)

**Context1:** A smith pumps bellows driving steady fresh air through dull forge charcoal.

**Context2:** A smith blocks the air intake starving fresh air to dull forge charcoal.

**Target1:** The charcoal does not stay dull.

**Target2:** The charcoal does not glow hot.

Review: 12w / 13w; 6w / 6w. Matched negated-target twin of `CF10b` with zero negation words in either context.

### CF10k (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`airflow_venting_and_ember_glow` | `grills_vent_open_vs_shut_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`CF10h` | parent=`CF10h`)

**Context1:** Holding glowing charcoal, the left grill keeps its vent open and the right grill keeps its vent shut.

**Context2:** Holding glowing charcoal, the left grill keeps its vent shut and the right grill keeps its vent open.

**Target1:** The right coals dim low over minutes.

**Target2:** The left coals dim low over minutes.

Review: 18w / 18w; 7w / 7w. Matched converse-polarity twin of `CF10h` querying the dimming shut grill.

### CF11a (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `match_dry_vs_soaked_pine_twigs` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Maya holds a lit match under dry pine wood twigs for several seconds.

**Context2:** Maya holds a lit match under soaked pine wood twigs for several seconds.

**Target1:** The twigs catch fire fast.

**Target2:** The twigs only steam dimly.

Review: 13w / 13w; 5w / 5w. Lit-match moisture contrast between dry vs soaked pine wood twigs; parent for `CF11i`.

### CF11b (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `lighter_dry_vs_wet_cardboard` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Ben aims a hot camp lighter at a dry cardboard tray for moments.

**Context2:** Ben aims a hot camp lighter at a wet cardboard tray for moments.

**Target1:** The tray ignites right away.

**Target2:** The tray stays wet and unlit.

Review: 13w / 13w; 5w / 6w. Camp-lighter moisture contrast between dry vs wet cardboard tray; zero context negation, parent for `CF11j`.

### CF11c (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `flint_dry_vs_drenched_straw` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Leo strikes bright flint sparks into dry straw beside camp.

**Context2:** Leo strikes bright flint sparks into drenched straw beside camp.

**Target1:** The straw flares bright quickly.

**Target2:** The straw rests cool inside.

Review: 10w / 10w; 5w / 5w. Flint-sparks moisture contrast between dry vs drenched straw; parent for `CF11k`.

### CF11d (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `sunbeam_dry_vs_damp_cotton` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Nora focuses sunlight through a lens onto dry cotton cloth for moments.

**Context2:** Nora focuses sunlight through a lens onto damp cotton cloth for moments.

**Target1:** The cloth chars and smokes.

**Target2:** The cloth dries out harmlessly.

Review: 12w / 12w; 5w / 5w. Focused-sunlight moisture contrast between dry vs damp cotton cloth.

### CF11e (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `burner_dry_vs_soaked_burlap` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Omar holds a dry burlap sack edge above a lit stove burner.

**Context2:** Omar holds a soaked burlap sack edge above a lit stove burner.

**Target1:** The edge blazes quickly.

**Target2:** The edge hisses safely.

Review: 12w / 12w; 4w / 4w. Stove-burner moisture contrast between dry vs soaked burlap.

### CF11f (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `shavings_vs_water_embers` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Kate tosses dry oak wood shavings onto glowing firepit embers.

**Context2:** Kate splashes cold water directly onto glowing firepit embers.

**Target1:** The pit leaps alive immediately.

**Target2:** The pit sizzles out immediately.

Review: 10w / 9w; 5w / 5w. Firepit-ember contrast between dry oak wood shavings vs cold water.

### CF11g (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `grinder_dry_vs_wet_sawdust` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Hot grinder sparks rain onto a pile of dry sawdust.

**Context2:** Hot grinder sparks rain onto a pile of wet sawdust.

**Target1:** The pile smolders and burns.

**Target2:** The pile cools every spark.

Review: 10w / 10w; 5w / 5w. Grinder-sparks moisture contrast between dry vs wet sawdust.

### CF11h (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `pine_sticks_dry_vs_wet_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Lit by matches, the left sticks are dry pine wood and the right sticks are wet pine wood.

**Context2:** Lit by matches, the left sticks are wet pine wood and the right sticks are dry pine wood.

**Target1:** The left sticks kindle quickly.

**Target2:** The right sticks kindle quickly.

Review: 18w / 18w; 5w / 5w. Exact word-bag object swap contrasting dry vs wet pine wood sticks; parent for converse `CF11l`.

### CF11i (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `match_dry_vs_soaked_pine_twigs` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`CF11a` | parent=`CF11a`)

**Context1:** Maya presses a lit match under dry pine wood twigs for several seconds.

**Context2:** Maya presses a lit match under soaked pine wood twigs for several seconds.

**Target1:** The twigs catch fire fast.

**Target2:** The twigs only steam dimly.

Review: 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `CF11a` replacing `holds` with `presses`.

### CF11j (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `lighter_dry_vs_wet_cardboard` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:6/6 | control=`target_form` | target_form=`negated` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`CF11b` | parent=`CF11b`)

**Context1:** Ben aims a hot camp lighter at a dry cardboard tray for moments.

**Context2:** Ben aims a hot camp lighter at a wet cardboard tray for moments.

**Target1:** The tray does not stay unlit.

**Target2:** The tray does not catch fire.

Review: 13w / 13w; 6w / 6w. Matched negated-target twin of `CF11b` with zero negation words in either context.

### CF11k (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `flint_dry_vs_drenched_straw` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`CF11c` | parent=`CF11c`)

**Context1:** Leo struck bright flint sparks into dry straw beside camp.

**Context2:** Leo struck bright flint sparks into drenched straw beside camp.

**Target1:** The straw flared bright quickly.

**Target2:** The straw rested cool inside.

Review: 10w / 10w; 5w / 5w. Matched past-tense twin of `CF11c`.

### CF11l (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`moisture_and_wet_vs_dry_ignition` | `pine_sticks_dry_vs_wet_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`CF11h` | parent=`CF11h`)

**Context1:** Lit by matches, the left sticks are dry pine wood and the right sticks are wet pine wood.

**Context2:** Lit by matches, the left sticks are wet pine wood and the right sticks are dry pine wood.

**Target1:** The right sticks sputter unlit.

**Target2:** The left sticks sputter unlit.

Review: 18w / 18w; 5w / 5w. Matched converse-polarity twin of `CF11h` querying the wet pine wood sticks.

### CF12a (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`reverse_oxygen_and_moisture_diagnosis` | `jar_vs_mesh_cover_reverse` | design=`outcome_swap__form_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Set under a lowered cover, a burning candle goes out within moments.

**Context2:** Set under a lowered cover, a burning candle burns on within moments.

**Target1:** The cover uses solid glass.

**Target2:** The cover uses wire mesh.

Review: 12w / 12w; 5w / 5w. Reverse smothering-cover diagnosis contrasting solid glass vs wire mesh; parent for `CF12j`.

### CF12b (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`reverse_oxygen_and_moisture_diagnosis` | `grill_vent_open_vs_shut_reverse` | design=`outcome_swap__condition_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Glowing inside a covered charcoal grill, the coals brighten steadily over minutes.

**Context2:** Glowing inside a covered charcoal grill, the coals dim gray over minutes.

**Target1:** The grill keeps vents open.

**Target2:** The grill keeps vents shut.

Review: 12w / 12w; 5w / 5w. Reverse grill-airflow diagnosis contrasting open vs shut vents; parent for past-tense `CF12k`.

### CF12c (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`reverse_oxygen_and_moisture_diagnosis` | `oxygen_vs_co2_splint_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:4/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Lowered into a clear jar, a glowing oak wood splint flares bright within seconds.

**Context2:** Lowered into a clear jar, a glowing oak wood splint dies out within seconds.

**Target1:** The jar contains oxygen.

**Target2:** The jar contains carbon dioxide.

Review: 14w / 14w; 4w / 5w. Reverse gas-jar diagnosis contrasting oxygen vs carbon dioxide.

### CF12d (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`reverse_oxygen_and_moisture_diagnosis` | `wet_vs_dry_kindling_reverse` | design=`outcome_swap__condition_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Touched by one match for moments, pine wood kindling stays unlit and steams.

**Context2:** Touched by one match for moments, pine wood kindling catches fire right away.

**Target1:** The kindling feels soaked wet.

**Target2:** The kindling feels bone dry.

Review: 13w / 13w; 5w / 5w. Reverse moisture-ignition diagnosis contrasting soaked wet vs bone dry pine wood kindling.

### CF12e (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`reverse_oxygen_and_moisture_diagnosis` | `sand_vs_sawdust_embers_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Dumped onto glowing embers, a dry scoop snuffs the fire right away.

**Context2:** Dumped onto glowing embers, a dry scoop bursts into fire right away.

**Target1:** The scoop carries dry sand.

**Target2:** The scoop carries sawdust.

Review: 12w / 12w; 5w / 4w. Reverse ember-scoop diagnosis contrasting dry sand vs sawdust.

### CF12f (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`reverse_oxygen_and_moisture_diagnosis` | `oxygen_cutoff_vs_supply_reverse` | design=`outcome_swap__condition_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`gas` | material_evidence=`anonymous_substance`)

**Context1:** Inside a test box, a lit candle goes out within seconds.

**Context2:** Inside a test box, a lit candle burns steady for minutes.

**Target1:** The chamber seals off oxygen.

**Target2:** The chamber draws in oxygen.

Review: 11w / 11w; 5w / 5w. Reverse oxygen-cutoff diagnosis for an anonymous candle chamber.

### CF12g (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`reverse_oxygen_and_moisture_diagnosis` | `water_vs_lighter_fluid_coals_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:4/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Poured onto glowing coals, a clear liquid hisses them out right away.

**Context2:** Poured onto glowing coals, a clear liquid lights them up right away.

**Target1:** The bottle holds water.

**Target2:** The bottle holds lighter fluid.

Review: 12w / 12w; 4w / 5w. Reverse coals-liquid diagnosis contrasting water vs lighter fluid.

### CF12h (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`reverse_oxygen_and_moisture_diagnosis` | `covers_smother_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`gas` | material_evidence=`anonymous_substance`)

**Context1:** Over lit candles, the left candle dies within moments and the right candle stays lit.

**Context2:** Over lit candles, the left candle stays lit and the right candle dies within moments.

**Target1:** The left cover blocks air.

**Target2:** The right cover blocks air.

Review: 15w / 15w; 5w / 5w. Exact word-bag object swap diagnosing which cover blocks air; parent for `CF12i`.

### CF12i (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`reverse_oxygen_and_moisture_diagnosis` | `covers_smother_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`household` | matter_class=`gas` | material_evidence=`anonymous_substance` | matched=`CF12h` | parent=`CF12h`)

**Context1:** Over lit candles, the right candle stays lit and the left candle dies within moments.

**Context2:** Over lit candles, the right candle dies within moments and the left candle stays lit.

**Target1:** The left cover blocks air.

**Target2:** The right cover blocks air.

Review: 15w / 15w; 5w / 5w. Strict mention-order twin of `CF12h`, preserving every word while naming the lit candle first.

### CF12j (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`reverse_oxygen_and_moisture_diagnosis` | `jar_vs_mesh_cover_reverse` | design=`outcome_swap__form_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`CF12a` | parent=`CF12a`)

**Context1:** Set under a lowered cover, a burning candle goes out within moments.

**Context2:** Set under a lowered cover, a burning candle burns on within moments.

**Target1:** The candle sits under glass.

**Target2:** The candle sits under wire mesh.

Review: 12w / 12w; 5w / 6w. Matched target-synonym twin of `CF12a` holding contexts fixed.

### CF12k (skill=`oxygen_supply_smothering_and_moisture_effects` | sub=`reverse_oxygen_and_moisture_diagnosis` | `grill_vent_open_vs_shut_reverse` | design=`outcome_swap__condition_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`tense` | tense=`past` | setting=`playground_sport` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`CF12b` | parent=`CF12b`)

**Context1:** Glowing inside a covered charcoal grill, the coals brightened steadily over minutes.

**Context2:** Glowing inside a covered charcoal grill, the coals dimmed gray over minutes.

**Target1:** The grill kept vents open.

**Target2:** The grill kept vents shut.

Review: 12w / 12w; 5w / 5w. Matched past-tense twin of `CF12b`.

### CF13a (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `plates_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`CF13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`CF13b`)

**Context1:** Resting in roaring coals for minutes, the left plate is thin oak wood and the right plate is thick steel.

**Context2:** Resting in roaring coals for minutes, the right plate is thin oak wood and the left plate is thick steel.

**Target1:** The left plate burns to ash.

**Target2:** The right plate burns to ash.

Review: 20w / 20w; 6w / 6w. Grid `CF13` aligned cell (`thin` paired with oak wood, `thick` with steel), correct entity first; parent for `CF13i`.

### CF13b (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `plates_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`CF13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`CF13a`)

**Context1:** Resting in roaring coals for minutes, the left plate is thick oak wood and the right plate is thin steel.

**Context2:** Resting in roaring coals for minutes, the right plate is thick oak wood and the left plate is thin steel.

**Target1:** The left plate burns to ash.

**Target2:** The right plate burns to ash.

Review: 20w / 20w; 6w / 6w. Grid `CF13` conflicting cell (`thick` paired with oak wood, `thin` with steel), correct entity first; parent for `CF13j`.

### CF13c (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `mat_thick_cardboard_vs_thin_fiberglass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya sets a thick cardboard mat into a crackling fireplace for minutes.

**Context2:** Maya sets a thin fiberglass mat into a crackling fireplace for minutes.

**Target1:** The mat catches fire.

**Target2:** The mat stays unburned.

Review: 12w / 12w; 4w / 4w. Conflicting thickness cue contrasting thick cardboard vs thin fiberglass; parent for passive `CF13k`.

### CF13d (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `layer_thick_pine_vs_thin_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen lays a thick pine wood board onto glowing firepit coals for minutes.

**Context2:** Owen lays a thin aluminum foil sheet onto glowing firepit coals for minutes.

**Target1:** The layer chars black.

**Target2:** The layer keeps intact.

Review: 13w / 13w; 4w / 4w. Conflicting thickness cue contrasting thick pine wood vs thin aluminum foil; parent for `CF13l`.

### CF13e (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `pad_thick_plywood_vs_thin_mesh` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Eli aims a lit torch across a thick plywood pad for moments.

**Context2:** Eli aims a lit torch across a thin wire mesh pad for moments.

**Target1:** The pad smokes heavily.

**Target2:** The pad sits unharmed.

Review: 12w / 13w; 4w / 4w. Conflicting thickness cue contrasting thick plywood vs thin wire mesh.

### CF13f (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `coaster_thick_cork_vs_thin_copper` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ben holds a thick cork coaster over a lit burner for moments.

**Context2:** Ben holds a thin copper coaster over a lit burner for moments.

**Target1:** The coaster smolders quickly.

**Target2:** The coaster rests unscorched.

Review: 12w / 12w; 4w / 4w. Conflicting thickness cue contrasting thick cork vs thin copper.

### CF13g (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `pad_thick_burlap_vs_thin_slate` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora rests a thick burlap pad against red camp embers for minutes.

**Context2:** Nora rests a thin slate pad against red camp embers for minutes.

**Target1:** The pad blackens completely.

**Target2:** The pad endures solid.

Review: 12w / 12w; 4w / 4w. Conflicting thickness cue contrasting thick burlap vs thin slate.

### CF13h (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `mats_thick_linen_vs_thin_porcelain_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sitting in glowing coals for minutes, the left mat is thick linen and the right mat is thin porcelain.

**Context2:** Sitting in glowing coals for minutes, the left mat is thin porcelain and the right mat is thick linen.

**Target1:** The left mat kindles.

**Target2:** The right mat kindles.

Review: 19w / 19w; 4w / 4w. Exact word-bag object swap contrasting thick linen vs thin porcelain mat.

### CF13i (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `plates_thickness_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`CF13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`CF13a` | parent=`CF13a`)

**Context1:** Resting in roaring coals for minutes, the right plate is thick steel and the left plate is thin oak wood.

**Context2:** Resting in roaring coals for minutes, the left plate is thick steel and the right plate is thin oak wood.

**Target1:** The left plate burns to ash.

**Target2:** The right plate burns to ash.

Review: 20w / 20w; 6w / 6w. Grid `CF13` aligned cell, correct entity second.

### CF13j (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `plates_thickness_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`CF13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`CF13b` | parent=`CF13b`)

**Context1:** Resting in roaring coals for minutes, the right plate is thin steel and the left plate is thick oak wood.

**Context2:** Resting in roaring coals for minutes, the left plate is thin steel and the right plate is thick oak wood.

**Target1:** The left plate burns to ash.

**Target2:** The right plate burns to ash.

Review: 20w / 20w; 6w / 6w. Grid `CF13` conflicting cell, correct entity second.

### CF13k (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `mat_thick_cardboard_vs_thin_fiberglass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/4 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`CF13c` | parent=`CF13c`)

**Context1:** A thick cardboard mat is set into a crackling fireplace for minutes by Maya.

**Context2:** A thin fiberglass mat is set into a crackling fireplace for minutes by Maya.

**Target1:** The mat catches fire.

**Target2:** The mat stays unburned.

Review: 14w / 14w; 4w / 4w. Matched passive-voice twin of `CF13c`.

### CF13l (skill=`combustion_and_fire_dissociation` | sub=`thickness_vs_solid_flammability` | `layer_thick_pine_vs_thin_foil` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`CF13d` | parent=`CF13d`)

**Context1:** Owen places a thick pine wood board onto glowing firepit coals for minutes.

**Context2:** Owen places a thin aluminum foil sheet onto glowing firepit coals for minutes.

**Target1:** The layer chars black.

**Target2:** The layer keeps intact.

Review: 13w / 13w; 4w / 4w. Matched synonym-predicate twin of `CF13d` replacing `lays` with `places`.

### CF14a (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `bowl_clear_alcohol_vs_dark_coffee` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Owen drops a hot spark into a shallow bowl of clear rubbing alcohol.

**Context2:** Owen drops a hot spark into a shallow bowl of dark black coffee.

**Target1:** The bowl flashes into fire.

**Target2:** The bowl snuffs the spark.

Review: 13w / 13w; 5w / 5w. Conflicting clarity/darkness cue contrasting clear rubbing alcohol vs dark black coffee; parent for `CF14i`.

### CF14b (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `puddle_clear_acetone_vs_dark_molasses` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Nora clicks a striker spark over a puddle of clear acetone.

**Context2:** Nora clicks a striker spark over a puddle of dark molasses.

**Target1:** The puddle catches fire fast.

**Target2:** The puddle stays unlit.

Review: 11w / 11w; 5w / 4w. Conflicting clarity/darkness cue contrasting clear acetone vs dark molasses; zero context negation, parent for `CF14j`.

### CF14c (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `cup_clear_ethanol_vs_dark_ink` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:4/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Maya lowers a lit match to a cup of clear ethanol.

**Context2:** Maya lowers a lit match to a cup of dark black ink.

**Target1:** The cup ignites quickly.

**Target2:** The cup cools the match.

Review: 11w / 12w; 4w / 5w. Conflicting clarity/darkness cue contrasting clear ethanol vs dark black ink; parent for past-tense `CF14l`.

### CF14d (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `tin_clear_lighter_fluid_vs_muddy_water` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Leo drops a lit match into a tin of clear lighter fluid.

**Context2:** Leo drops a lit match into a tin of dark muddy water.

**Target1:** The tin flares bright.

**Target2:** The tin quenches it.

Review: 12w / 12w; 4w / 4w. Conflicting clarity/darkness cue contrasting clear lighter fluid vs dark muddy water.

### CF14e (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `tray_clear_camping_fuel_vs_chocolate_milk` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** A worker strikes a spark near an open tray of clear camping fuel.

**Context2:** A worker strikes a spark near an open tray of dark chocolate milk.

**Target1:** The tray blazes right up.

**Target2:** The tray rests untouched.

Review: 13w / 13w; 5w / 4w. Conflicting clarity/darkness cue contrasting clear camping fuel vs dark chocolate milk.

### CF14f (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `spill_clear_mineral_spirits_vs_maple_syrup` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Kate sends a spark onto an open spill of clear mineral spirits.

**Context2:** Kate sends a spark onto an open spill of dark maple syrup.

**Target1:** The spill burns steadily.

**Target2:** The spill endures cold.

Review: 12w / 12w; 4w / 4w. Conflicting clarity/darkness cue contrasting clear mineral spirits vs dark maple syrup.

### CF14g (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `pan_clear_turpentine_vs_tomato_juice` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Ben aims a hot spark at a shallow pan of clear turpentine.

**Context2:** Ben aims a hot spark at a shallow pan of dark tomato juice.

**Target1:** The pan lights immediately.

**Target2:** The pan keeps dark.

Review: 12w / 13w; 4w / 4w. Conflicting clarity/darkness cue contrasting clear turpentine vs dark tomato juice.

### CF14h (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `bowls_clear_gasoline_vs_dark_honey_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Sparked equally in shallow bowls, the left liquid is clear gasoline and the right liquid is dark honey.

**Context2:** Sparked equally in shallow bowls, the left liquid is dark honey and the right liquid is clear gasoline.

**Target1:** The left bowl kindles.

**Target2:** The right bowl kindles.

Review: 18w / 18w; 4w / 4w. Exact word-bag object swap contrasting clear gasoline vs dark honey; parent for converse `CF14k`.

### CF14i (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `bowl_clear_alcohol_vs_dark_coffee` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF14a` | parent=`CF14a`)

**Context1:** Owen drops a hot spark into a shallow bowl of clear rubbing alcohol.

**Context2:** Owen drops a hot spark into a shallow bowl of dark black coffee.

**Target1:** The bowl bursts into fire.

**Target2:** The bowl douses the spark.

Review: 13w / 13w; 5w / 5w. Matched target-synonym twin of `CF14a` holding contexts fixed.

### CF14j (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `puddle_clear_acetone_vs_dark_molasses` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF14b` | parent=`CF14b`)

**Context1:** Nora clicks a striker spark over a puddle of clear acetone.

**Context2:** Nora clicks a striker spark over a puddle of dark molasses.

**Target1:** The puddle does not stay unlit.

**Target2:** The puddle does not catch fire.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `CF14b` with zero negation words in either context.

### CF14k (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `bowls_clear_gasoline_vs_dark_honey_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF14h` | parent=`CF14h`)

**Context1:** Sparked equally in shallow bowls, the left liquid is clear gasoline and the right liquid is dark honey.

**Context2:** Sparked equally in shallow bowls, the left liquid is dark honey and the right liquid is clear gasoline.

**Target1:** The right bowl sits unlit.

**Target2:** The left bowl sits unlit.

Review: 18w / 18w; 5w / 5w. Matched converse-polarity twin of `CF14h` querying dark honey.

### CF14l (skill=`combustion_and_fire_dissociation` | sub=`clarity_and_color_vs_liquid_flammability` | `cup_clear_ethanol_vs_dark_ink` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:4/5 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`nature` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF14c` | parent=`CF14c`)

**Context1:** Maya lowered a lit match to a cup of clear ethanol.

**Context2:** Maya lowered a lit match to a cup of dark black ink.

**Target1:** The cup ignited quickly.

**Target2:** The cup cooled the match.

Review: 11w / 12w; 4w / 5w. Matched past-tense twin of `CF14c`.

### CF15a (skill=`combustion_and_fire_dissociation` | sub=`fuel_amount_vs_oxygen_and_moisture` | `charcoal_huge_sealed_vs_small_open` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Leo shuts a huge pile of burning charcoal inside a tight drum away from air.

**Context2:** Leo lifts a small pile of burning charcoal onto an airy wire mesh grate.

**Target1:** The charcoal dies out within minutes.

**Target2:** The charcoal glows bright within minutes.

Review: 15w / 14w; 6w / 6w. Conflicting fuel-amount cue contrasting sealed huge charcoal vs open small charcoal; parent for `CF15i`.

### CF15b (skill=`combustion_and_fire_dissociation` | sub=`fuel_amount_vs_oxygen_and_moisture` | `straw_huge_soaked_vs_small_dry` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Kate holds a lit match under a huge mound of soaked straw for several seconds.

**Context2:** Kate holds a lit match under a tiny pinch of dry straw for several seconds.

**Target1:** The straw only steams unlit.

**Target2:** The straw flares right up.

Review: 15w / 15w; 5w / 5w. Conflicting fuel-amount cue contrasting huge soaked straw vs tiny dry straw; zero context negation, parent for `CF15j`.

### CF15c (skill=`combustion_and_fire_dissociation` | sub=`fuel_amount_vs_oxygen_and_moisture` | `oil_large_capped_vs_small_open` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance`)

**Context1:** Maya caps a large pot of burning cooking oil with a tight steel lid.

**Context2:** Maya leaves a small dish of burning cooking oil open to fresh air.

**Target1:** The oil snuffs out within seconds.

**Target2:** The oil keeps burning for minutes.

Review: 14w / 13w; 6w / 6w. Conflicting fuel-amount cue contrasting capped large pot vs open small dish of burning oil; parent for `CF15k`.

### CF15d (skill=`combustion_and_fire_dissociation` | sub=`fuel_amount_vs_oxygen_and_moisture` | `candle_tall_jar_vs_short_mesh` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Nora lowers a tight glass jar over a tall burning candle.

**Context2:** Nora sets an open wire mesh hood over a short burning candle.

**Target1:** The candle fades within moments.

**Target2:** The candle shines steadily on.

Review: 11w / 12w; 5w / 5w. Conflicting fuel-amount cue contrasting tall jar-covered vs short open-mesh burning candle.

### CF15e (skill=`combustion_and_fire_dissociation` | sub=`fuel_amount_vs_oxygen_and_moisture` | `oak_huge_sand_vs_small_fanned` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen dumps dry sand thickly over a huge heap of burning oak wood logs.

**Context2:** Owen fans brisk air gently over a small stack of burning oak wood sticks.

**Target1:** The wood cools right away.

**Target2:** The wood blazes right up.

Review: 14w / 14w; 5w / 5w. Conflicting fuel-amount cue contrasting sand-buried large oak logs vs fanned small oak sticks.

### CF15f (skill=`combustion_and_fire_dissociation` | sub=`fuel_amount_vs_oxygen_and_moisture` | `cardboard_thick_soaked_vs_thin_dry` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Ben aims a hot camp lighter under a thick soaked cardboard slab for moments.

**Context2:** Ben aims a hot camp lighter under a thin dry cardboard scrap for moments.

**Target1:** The cardboard hisses safely.

**Target2:** The cardboard catches fire.

Review: 14w / 14w; 4w / 4w. Conflicting fuel-amount cue contrasting thick soaked vs thin dry cardboard.

### CF15g (skill=`combustion_and_fire_dissociation` | sub=`fuel_amount_vs_oxygen_and_moisture` | `sawdust_huge_wet_vs_small_dry` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Eli drops hot grinder sparks onto a huge wet mound of sawdust.

**Context2:** Eli drops hot grinder sparks onto a small dry pinch of sawdust.

**Target1:** The sawdust rests cold.

**Target2:** The sawdust smolders quickly.

Review: 12w / 12w; 4w / 4w. Conflicting fuel-amount cue contrasting huge wet vs small dry sawdust.

### CF15h (skill=`combustion_and_fire_dissociation` | sub=`fuel_amount_vs_oxygen_and_moisture` | `burlap_small_dry_vs_huge_soaked_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`porous_solid` | material_evidence=`named_substance`)

**Context1:** Lit by matches, the left stack is small dry burlap and the right stack is huge soaked burlap.

**Context2:** Lit by matches, the left stack is huge soaked burlap and the right stack is small dry burlap.

**Target1:** The left stack kindles.

**Target2:** The right stack kindles.

Review: 18w / 18w; 4w / 4w. Exact word-bag object swap contrasting small dry vs huge soaked burlap.

### CF15i (skill=`combustion_and_fire_dissociation` | sub=`fuel_amount_vs_oxygen_and_moisture` | `charcoal_huge_sealed_vs_small_open` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/14, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`CF15a` | parent=`CF15a`)

**Context1:** Leo closes a huge pile of burning charcoal inside a tight drum away from air.

**Context2:** Leo raises a small pile of burning charcoal onto an airy wire mesh grate.

**Target1:** The charcoal dies out within minutes.

**Target2:** The charcoal glows bright within minutes.

Review: 15w / 14w; 6w / 6w. Matched synonym-predicate twin of `CF15a` replacing `shuts`/`lifts` with `closes`/`raises`.

### CF15j (skill=`combustion_and_fire_dissociation` | sub=`fuel_amount_vs_oxygen_and_moisture` | `straw_huge_soaked_vs_small_dry` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`porous_solid` | material_evidence=`named_substance` | matched=`CF15b` | parent=`CF15b`)

**Context1:** Kate holds a lit match under a huge mound of soaked straw for several seconds.

**Context2:** Kate holds a lit match under a tiny pinch of dry straw for several seconds.

**Target1:** The straw does not catch fire.

**Target2:** The straw does not stay unlit.

Review: 15w / 15w; 6w / 6w. Matched negated-target twin of `CF15b` with zero negation words in either context.

### CF15k (skill=`combustion_and_fire_dissociation` | sub=`fuel_amount_vs_oxygen_and_moisture` | `oil_large_capped_vs_small_open` | design=`condition_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workshop_shipping` | matter_class=`liquid` | material_evidence=`named_substance` | matched=`CF15c` | parent=`CF15c`)

**Context1:** Maya capped a large pot of burning cooking oil with a tight steel lid.

**Context2:** Maya left a small dish of burning cooking oil open to fresh air.

**Target1:** The oil snuffed out within seconds.

**Target2:** The oil kept burning for minutes.

Review: 14w / 13w; 6w / 6w. Matched past-tense twin of `CF15c`.

### CF16a (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `blocks_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`CF16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`CF16b`)

**Context1:** Sitting in roaring coals for minutes, the left block is light oak wood and the right block is heavy pumice.

**Context2:** Sitting in roaring coals for minutes, the right block is light oak wood and the left block is heavy pumice.

**Target1:** The left block burns down.

**Target2:** The right block burns down.

Review: 20w / 20w; 5w / 5w. Grid `CF16` aligned cell (`light` paired with oak wood, `heavy` with pumice), correct entity first; parent for `CF16i`.

### CF16b (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `blocks_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`CF16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`CF16a`)

**Context1:** Sitting in roaring coals for minutes, the left block is heavy oak wood and the right block is light pumice.

**Context2:** Sitting in roaring coals for minutes, the right block is heavy oak wood and the left block is light pumice.

**Target1:** The left block burns down.

**Target2:** The right block burns down.

Review: 20w / 20w; 5w / 5w. Grid `CF16` conflicting cell (`heavy` paired with oak wood, `light` with pumice), correct entity first; parent for `CF16j`.

### CF16c (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `panel_heavy_plywood_vs_light_aluminum` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Eli aims a hot torch at a heavy plywood panel for moments.

**Context2:** Eli aims a hot torch at a light aluminum panel for moments.

**Target1:** The panel chars black.

**Target2:** The panel stays unburned.

Review: 12w / 12w; 4w / 4w. Conflicting weight cue contrasting heavy plywood vs light aluminum panel; parent for `CF16k`.

### CF16d (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `board_heavy_pine_vs_light_fiberglass` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya sets a heavy pine wood board inside a crackling fireplace for minutes.

**Context2:** Maya sets a light fiberglass board inside a crackling fireplace for minutes.

**Target1:** The board catches fire.

**Target2:** The board remains intact.

Review: 13w / 12w; 4w / 4w. Conflicting weight cue contrasting heavy pine wood vs light fiberglass board.

### CF16e (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `block_heavy_charcoal_vs_light_titanium` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A welder holds a hot torch against a heavy charcoal block for moments.

**Context2:** A welder holds a hot torch against a light titanium block for moments.

**Target1:** The block glows to ash.

**Target2:** The block sits solid.

Review: 13w / 13w; 5w / 4w. Conflicting weight cue contrasting heavy charcoal vs light titanium block.

### CF16f (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `tray_heavy_cardboard_vs_light_porcelain` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Kate lays a heavy cardboard tray into hot firepit coals for minutes.

**Context2:** Kate lays a light porcelain tray into hot firepit coals for minutes.

**Target1:** The tray crumbles to ash.

**Target2:** The tray endures whole.

Review: 12w / 12w; 5w / 4w. Conflicting weight cue contrasting heavy cardboard vs light porcelain tray.

### CF16g (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `disc_heavy_cork_vs_light_ceramic` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ben leaves a heavy cork disc inside a roaring stove for minutes.

**Context2:** Ben leaves a light ceramic disc inside a roaring stove for minutes.

**Target1:** The disc turns to smoke.

**Target2:** The disc keeps firm shape.

Review: 12w / 12w; 5w / 5w. Conflicting weight cue contrasting heavy cork vs light ceramic disc.

### CF16h (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `slabs_heavy_oak_vs_light_aluminum_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Resting on glowing coals for minutes, the left slab is heavy oak wood and the right slab is light aluminum.

**Context2:** Resting on glowing coals for minutes, the left slab is light aluminum and the right slab is heavy oak wood.

**Target1:** The left slab ignites.

**Target2:** The right slab ignites.

Review: 20w / 20w; 4w / 4w. Exact word-bag object swap contrasting heavy oak wood vs light aluminum slab; parent for converse `CF16l`.

### CF16i (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `blocks_weight_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`grid` | grid=`CF16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`CF16a` | parent=`CF16a`)

**Context1:** Sitting in roaring coals for minutes, the right block is heavy pumice and the left block is light oak wood.

**Context2:** Sitting in roaring coals for minutes, the left block is heavy pumice and the right block is light oak wood.

**Target1:** The left block burns down.

**Target2:** The right block burns down.

Review: 20w / 20w; 5w / 5w. Grid `CF16` aligned cell, correct entity second.

### CF16j (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `blocks_weight_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`grid` | grid=`CF16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`CF16b` | parent=`CF16b`)

**Context1:** Sitting in roaring coals for minutes, the right block is light pumice and the left block is heavy oak wood.

**Context2:** Sitting in roaring coals for minutes, the left block is light pumice and the right block is heavy oak wood.

**Target1:** The left block burns down.

**Target2:** The right block burns down.

Review: 20w / 20w; 5w / 5w. Grid `CF16` conflicting cell, correct entity second.

### CF16k (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `panel_heavy_plywood_vs_light_aluminum` | design=`substance_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`CF16c` | parent=`CF16c`)

**Context1:** Eli aims a hot torch at a heavy plywood panel for moments.

**Context2:** Eli aims a hot torch at a light aluminum panel for moments.

**Target1:** The panel scorches dark.

**Target2:** The panel holds unharmed.

Review: 12w / 12w; 4w / 4w. Matched target-synonym twin of `CF16c` holding contexts fixed.

### CF16l (skill=`combustion_and_fire_dissociation` | sub=`weight_and_bulk_vs_fire_resistance` | `slabs_heavy_oak_vs_light_aluminum_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:20/20, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`CF16h` | parent=`CF16h`)

**Context1:** Resting on glowing coals for minutes, the left slab is heavy oak wood and the right slab is light aluminum.

**Context2:** Resting on glowing coals for minutes, the left slab is light aluminum and the right slab is heavy oak wood.

**Target1:** The right slab resists fire.

**Target2:** The left slab resists fire.

Review: 20w / 20w; 5w / 5w. Matched converse-polarity twin of `CF16h` querying the aluminum slab.
