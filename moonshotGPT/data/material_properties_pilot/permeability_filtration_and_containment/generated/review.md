# Material properties: permeability_filtration_and_containment

Compiled release `material_properties_v0_1` containing **118 pairs** across **1 family**, **4 skills**, **16 sub-scenarios**, and **64 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `permeability_filtration_and_containment` | `waterproof_vs_porous_and_absorbent` | 4 | 16 | 29 (16 + 13) | 25.00% |
| `permeability_filtration_and_containment` | `mesh_sieve_and_filtration` | 4 | 16 | 29 (16 + 13) | 25.00% |
| `permeability_filtration_and_containment` | `airtight_vs_breathable_barriers` | 4 | 16 | 29 (16 + 13) | 25.00% |
| `permeability_filtration_and_containment` | `permeability_and_containment_dissociation` | 4 | 16 | 31 (16 + 15) | 25.00% |

## Family: `permeability_filtration_and_containment` (64 scenes, 118 pairs)

### PF01a (skill=`waterproof_vs_porous_and_absorbent` | sub=`shedding_rain_and_spills` | `vinyl_tarp_vs_cotton_cloth_pack` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Rain pelts a vinyl tarp draped over a dry camp pack.

**Context2:** Rain pelts cotton cloth draped over a dry camp pack.

**Target1:** The pack stays dry underneath.

**Target2:** The pack gets wet underneath.

Review: 11w / 10w; 5w / 5w. Outdoors baseline contrasting waterproof vinyl tarp vs porous cotton cloth; parent for passive `PF01f`.

### PF01b (skill=`waterproof_vs_porous_and_absorbent` | sub=`shedding_rain_and_spills` | `plastic_wrap_vs_cheesecloth_bowl` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:7/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya pours water over plastic wrap stretched across a dry bowl.

**Context2:** Maya pours water over cheesecloth stretched across a dry bowl.

**Target1:** Water pools on top of the cover.

**Target2:** Water drips straight into the bowl.

Review: 11w / 10w; 7w / 6w. Household baseline contrasting impermeable plastic wrap vs open-weave cheesecloth; parent for `PF01g`.

### PF01c (skill=`waterproof_vs_porous_and_absorbent` | sub=`shedding_rain_and_spills` | `rubber_vs_felt_downpour` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** During a downpour, Leo holds a sheet of rubber overhead.

**Context2:** During a downpour, Leo holds a sheet of felt overhead.

**Target1:** Rain runs off the edges.

**Target2:** Rain soaks right through onto Leo.

Review: 10w / 10w; 5w / 6w. Street-rain baseline contrasting waterproof rubber vs porous felt.

### PF01d (skill=`waterproof_vs_porous_and_absorbent` | sub=`shedding_rain_and_spills` | `aprons_rubber_vs_burlap_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Water splashes two aprons: the red apron is rubber and the blue apron is burlap.

**Context2:** Water splashes two aprons: the blue apron is rubber and the red apron is burlap.

**Target1:** Water leaks through the blue apron.

**Target2:** Water leaks through the red apron.

Review: 15w / 15w; 6w / 6w. Exact word-bag swap (`red` ↔ `blue`) contrasting rubber vs burlap aprons; parent for `PF01e`.

### PF01e (skill=`waterproof_vs_porous_and_absorbent` | sub=`shedding_rain_and_spills` | `aprons_rubber_vs_burlap_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:6/6 | control=`mention_order` | mention_order=`primary_first` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF01d` | parent=`PF01d`)

**Context1:** Water splashes two aprons: the blue apron is burlap and the red apron is rubber.

**Context2:** Water splashes two aprons: the red apron is burlap and the blue apron is rubber.

**Target1:** Water leaks through the blue apron.

**Target2:** Water leaks through the red apron.

Review: 15w / 15w; 6w / 6w. Strict mention-order twin of `PF01d`, preserving every word while naming the porous burlap apron first.

### PF01f (skill=`waterproof_vs_porous_and_absorbent` | sub=`shedding_rain_and_spills` | `vinyl_tarp_vs_cotton_cloth_pack` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/12, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`PF01a` | parent=`PF01a`)

**Context1:** A vinyl tarp draped over a dry camp pack is pelted by rain.

**Context2:** Cotton cloth draped over a dry camp pack is pelted by rain.

**Target1:** The pack stays dry underneath.

**Target2:** The pack gets wet underneath.

Review: 13w / 12w; 5w / 5w. Matched passive-voice twin of `PF01a` holding targets fixed.

### PF01g (skill=`waterproof_vs_porous_and_absorbent` | sub=`shedding_rain_and_spills` | `plastic_wrap_vs_cheesecloth_bowl` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF01b` | parent=`PF01b`)

**Context1:** Maya pours water over plastic wrap stretched across a dry bowl.

**Context2:** Maya pours water over cheesecloth stretched across a dry bowl.

**Target1:** The cover holds water above.

**Target2:** Liquid runs through below.

Review: 11w / 10w; 5w / 4w. Matched target-synonym twin of `PF01b` holding contexts fixed.

### PF02a (skill=`waterproof_vs_porous_and_absorbent` | sub=`soaking_up_vs_beading_on_top` | `foam_sponge_vs_silicone_milk` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora presses a dry foam sponge onto a spill of milk.

**Context2:** Nora presses a silicone pad onto a spill of milk.

**Target1:** The milk absorbs into the material.

**Target2:** The milk pools around the outside.

Review: 11w / 10w; 6w / 6w. Household spill baseline contrasting absorbent foam sponge vs non-porous silicone; parent for `PF02e`.

### PF02b (skill=`waterproof_vs_porous_and_absorbent` | sub=`soaking_up_vs_beading_on_top` | `brick_vs_glass_raindrops` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Raindrops land on a dry brick resting on a porch step.

**Context2:** Raindrops land on a glass pane resting on a porch step.

**Target1:** Moisture sinks into the surface.

**Target2:** Drops bead across the surface.

Review: 11w / 11w; 5w / 5w. Porch-rain baseline contrasting porous brick vs non-porous glass with zero context negation; parent for `PF02f`.

### PF02c (skill=`waterproof_vs_porous_and_absorbent` | sub=`soaking_up_vs_beading_on_top` | `paper_towel_vs_soft_wax_juice` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Eli presses paper towel against spilled apple juice on a bench.

**Context2:** Eli presses soft wax against spilled apple juice on a bench.

**Target1:** The juice wicks up right away.

**Target2:** The juice smears across the top.

Review: 11w / 11w; 6w / 6w. Matched-article baseline contrasting absorbent paper towel vs water-repellent soft wax.

### PF02d (skill=`waterproof_vs_porous_and_absorbent` | sub=`soaking_up_vs_beading_on_top` | `blocks_pumice_vs_hard_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Dipped in cooking oil, the tan block is pumice and the gray block is hard plastic.

**Context2:** Dipped in cooking oil, the gray block is pumice and the tan block is hard plastic.

**Target1:** The tan block sucks in oil.

**Target2:** The gray block sucks in oil.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting porous pumice vs non-porous hard plastic; parent for `PF02g`.

### PF02e (skill=`waterproof_vs_porous_and_absorbent` | sub=`soaking_up_vs_beading_on_top` | `foam_sponge_vs_silicone_milk` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF02a` | parent=`PF02a`)

**Context1:** Nora sets a dry foam sponge down over spilled milk.

**Context2:** Nora sets a silicone pad down over spilled milk.

**Target1:** The milk absorbs into the material.

**Target2:** The milk pools around the outside.

Review: 10w / 9w; 6w / 6w. Matched synonym-predicate twin of `PF02a` holding targets fixed.

### PF02f (skill=`waterproof_vs_porous_and_absorbent` | sub=`soaking_up_vs_beading_on_top` | `brick_vs_glass_raindrops` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/5 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF02b` | parent=`PF02b`)

**Context1:** Raindrops land on a dry brick resting on a porch step.

**Context2:** Raindrops land on a glass pane resting on a porch step.

**Target1:** Raindrops do not sit on top.

**Target2:** Moisture does not sink inside.

Review: 11w / 11w; 6w / 5w. Matched negated-target twin of `PF02b` with zero negation in contexts.

### PF02g (skill=`waterproof_vs_porous_and_absorbent` | sub=`soaking_up_vs_beading_on_top` | `blocks_pumice_vs_hard_plastic_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF02d` | parent=`PF02d`)

**Context1:** Dipped in cooking oil, the tan block is pumice and the gray block is hard plastic.

**Context2:** Dipped in cooking oil, the gray block is pumice and the tan block is hard plastic.

**Target1:** Oil slides off the gray block.

**Target2:** Oil slides off the tan block.

Review: 16w / 16w; 6w / 6w. Matched target-polarity converse of `PF02d` querying the hard plastic block on identical contexts.

### PF03a (skill=`waterproof_vs_porous_and_absorbent` | sub=`liquid_containment_and_linings` | `ceramic_vs_unglazed_clay_pot` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tara fills a ceramic pot with water and sets it on a counter.

**Context2:** Tara fills an unglazed clay pot with water and sets it on a counter.

**Target1:** The outer wall remains dry.

**Target2:** Dampness sweats through the wall.

Review: 13w / 14w; 5w / 5w. Household vessel baseline contrasting glazed ceramic vs porous unglazed clay; parent for `PF03e`.

### PF03b (skill=`waterproof_vs_porous_and_absorbent` | sub=`liquid_containment_and_linings` | `hard_plastic_vs_cardboard_oil` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen empties cooking oil into a hard plastic tub on a bench.

**Context2:** Owen empties cooking oil into a cardboard box on a bench.

**Target1:** The walls contain the oil cleanly.

**Target2:** Oil stains and seeps through.

Review: 12w / 11w; 6w / 5w. Workshop containment baseline contrasting hard plastic vs cardboard with zero context negation; parent for `PF03f`.

### PF03c (skill=`waterproof_vs_porous_and_absorbent` | sub=`liquid_containment_and_linings` | `aluminum_foil_vs_tissue_paper_bench` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Ben spreads aluminum foil over a wet park bench before sitting down.

**Context2:** Ben spreads tissue paper over a wet park bench before sitting down.

**Target1:** The sheet shields his clothes.

**Target2:** Wetness bleeds straight onto him.

Review: 12w / 12w; 5w / 5w. Park-bench liner contrast between waterproof aluminum foil vs absorbent tissue paper; parent for past-tense `PF03g`.

### PF03d (skill=`waterproof_vs_porous_and_absorbent` | sub=`liquid_containment_and_linings` | `wraps_plastic_wrap_vs_paper_towel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Resting in shallow water, the green parcel uses plastic wrap and the gold parcel uses paper towel.

**Context2:** Resting in shallow water, the gold parcel uses plastic wrap and the green parcel uses paper towel.

**Target1:** The green parcel stays dry inside.

**Target2:** The gold parcel stays dry inside.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`green` ↔ `gold`) contrasting plastic wrap vs paper towel parcels; parent for `PF03h`.

### PF03e (skill=`waterproof_vs_porous_and_absorbent` | sub=`liquid_containment_and_linings` | `ceramic_vs_unglazed_clay_pot` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF03a` | parent=`PF03a`)

**Context1:** Tara pours water into a ceramic pot and leaves it on a shelf.

**Context2:** Tara pours water into an unglazed clay pot and leaves it on a shelf.

**Target1:** The outer wall remains dry.

**Target2:** Dampness sweats through the wall.

Review: 13w / 14w; 5w / 5w. Matched synonym-predicate twin of `PF03a` holding targets fixed.

### PF03f (skill=`waterproof_vs_porous_and_absorbent` | sub=`liquid_containment_and_linings` | `hard_plastic_vs_cardboard_oil` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF03b` | parent=`PF03b`)

**Context1:** Owen empties cooking oil into a hard plastic tub on a bench.

**Context2:** Owen empties cooking oil into a cardboard box on a bench.

**Target1:** Oil does not bleed through.

**Target2:** The walls do not hold cleanly.

Review: 12w / 11w; 5w / 6w. Matched negated-target twin of `PF03b` with zero negation in contexts.

### PF03g (skill=`waterproof_vs_porous_and_absorbent` | sub=`liquid_containment_and_linings` | `aluminum_foil_vs_tissue_paper_bench` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`tense` | tense=`past` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`PF03c` | parent=`PF03c`)

**Context1:** Ben spread aluminum foil over a wet park bench before sitting down.

**Context2:** Ben spread tissue paper over a wet park bench before sitting down.

**Target1:** The sheet shielded his clothes.

**Target2:** Wetness bled straight onto him.

Review: 12w / 12w; 5w / 5w. Matched past-tense twin of `PF03c`.

### PF03h (skill=`waterproof_vs_porous_and_absorbent` | sub=`liquid_containment_and_linings` | `wraps_plastic_wrap_vs_paper_towel_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF03d` | parent=`PF03d`)

**Context1:** Resting in shallow water, the green parcel uses plastic wrap and the gold parcel uses paper towel.

**Context2:** Resting in shallow water, the gold parcel uses plastic wrap and the green parcel uses paper towel.

**Target1:** Water soaks into the gold parcel.

**Target2:** Water soaks into the green parcel.

Review: 17w / 17w; 6w / 6w. Matched target-polarity converse of `PF03d` querying the paper towel parcel on identical contexts.

### PF04a (skill=`waterproof_vs_porous_and_absorbent` | sub=`reverse_waterproof_or_absorbent` | `rain_firewood_sheet_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/15, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** When rain hits a sheet over firewood, water runs right off and the logs stay dry.

**Context2:** When rain hits a sheet over firewood, water drips straight through and soaks the logs.

**Target1:** The cover uses vinyl tarp.

**Target2:** The cover uses cotton cloth.

Review: 16w / 15w; 5w / 5w. Reverse substance diagnosis omitting `"waterproof"`/`"porous"` from targets; parent for `PF04f`.

### PF04b (skill=`waterproof_vs_porous_and_absorbent` | sub=`reverse_waterproof_or_absorbent` | `spilled_vinegar_pad_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:6/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Pressed onto spilled vinegar, a dry pad absorbs the puddle and grows heavy.

**Context2:** Pressed onto spilled vinegar, a dry pad leaves the puddle untouched on the counter.

**Target1:** The pad consists of foam sponge.

**Target2:** The pad consists of silicone.

Review: 13w / 14w; 6w / 5w. Reverse substance diagnosis from absorption vs beading; parent for past-tense `PF04g`.

### PF04c (skill=`waterproof_vs_porous_and_absorbent` | sub=`reverse_waterproof_or_absorbent` | `stretched_sheet_water_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:4/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`anonymous_substance`)

**Context1:** Poured onto a pinned sheet, water pools on top and leaves the bench dry.

**Context2:** Poured onto a pinned sheet, water passes right through and wets the bench.

**Target1:** The sheet resists moisture.

**Target2:** The sheet lets moisture seep.

Review: 14w / 13w; 4w / 5w. Anonymous-substance reverse diagnostic on stretched waterproof vs porous sheet.

### PF04d (skill=`waterproof_vs_porous_and_absorbent` | sub=`reverse_waterproof_or_absorbent` | `slabs_rain_soak_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Sprayed with water, the brown slab darkens as moisture sinks in while the gray slab sheds drops.

**Context2:** Sprayed with water, the gray slab darkens as moisture sinks in while the brown slab sheds drops.

**Target1:** The brown slab contains pores.

**Target2:** The gray slab contains pores.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `PF04e`.

### PF04e (skill=`waterproof_vs_porous_and_absorbent` | sub=`reverse_waterproof_or_absorbent` | `slabs_rain_soak_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`anonymous_substance` | matched=`PF04d` | parent=`PF04d`)

**Context1:** Sprayed with water, the gray slab sheds drops while the brown slab darkens as moisture sinks in.

**Context2:** Sprayed with water, the brown slab sheds drops while the gray slab darkens as moisture sinks in.

**Target1:** The brown slab contains pores.

**Target2:** The gray slab contains pores.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `PF04d`, preserving every word while naming the porous slab second.

### PF04f (skill=`waterproof_vs_porous_and_absorbent` | sub=`reverse_waterproof_or_absorbent` | `rain_firewood_sheet_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/15, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`PF04a` | parent=`PF04a`)

**Context1:** When rain hits a sheet over firewood, water runs right off and the logs stay dry.

**Context2:** When rain hits a sheet over firewood, water drips straight through and soaks the logs.

**Target1:** Vinyl tarp forms the cover.

**Target2:** Cotton cloth forms the cover.

Review: 16w / 15w; 5w / 5w. Matched target-synonym twin of `PF04a` holding contexts fixed.

### PF04g (skill=`waterproof_vs_porous_and_absorbent` | sub=`reverse_waterproof_or_absorbent` | `spilled_vinegar_pad_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:6/5 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF04b` | parent=`PF04b`)

**Context1:** Pressed onto spilled vinegar, a dry pad absorbed the puddle and grew heavy.

**Context2:** Pressed onto spilled vinegar, a dry pad left the puddle untouched on the counter.

**Target1:** The pad consisted of foam sponge.

**Target2:** The pad consisted of silicone.

Review: 13w / 14w; 6w / 5w. Matched past-tense twin of `PF04b`.

### PF05a (skill=`mesh_sieve_and_filtration` | sub=`separating_liquids_from_solids` | `water_vs_gravel_wire_mesh` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sam pours water onto a wire mesh screen over a bucket.

**Context2:** Sam pours gravel onto a wire mesh screen over a bucket.

**Target1:** The bucket catches the pour.

**Target2:** The screen catches the pour.

Review: 11w / 11w; 5w / 5w. Outdoors baseline contrasting liquid water vs coarse gravel over wire mesh with neutral minimal-pair targets; parent for passive `PF05f`.

### PF05b (skill=`mesh_sieve_and_filtration` | sub=`separating_liquids_from_solids` | `black_coffee_vs_grounds_filter` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:4/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora tips black coffee into a coffee filter over a mug.

**Context2:** Nora tips dry coffee grounds into a coffee filter over a mug.

**Target1:** The mug fills underneath.

**Target2:** The mug stays empty underneath.

Review: 11w / 12w; 4w / 5w. Fine-filter liquid vs solid baseline with zero lexical overlap in targets; parent for `PF05g`.

### PF05c (skill=`mesh_sieve_and_filtration` | sub=`separating_liquids_from_solids` | `clear_broth_vs_dry_pasta_cheesecloth` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya ladles clear broth onto cheesecloth laid across a pot.

**Context2:** Maya ladles dry pasta onto cheesecloth laid across a pot.

**Target1:** The pot collects the portion.

**Target2:** The cheesecloth traps the portion.

Review: 10w / 10w; 5w / 5w. Kitchen cheesecloth straining baseline contrasting liquid broth vs rigid dry pasta.

### PF05d (skill=`mesh_sieve_and_filtration` | sub=`separating_liquids_from_solids` | `cups_juice_vs_beads_colander_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tipped into a colander, the red cup holds apple juice and the blue cup holds plastic beads.

**Context2:** Tipped into a colander, the blue cup holds apple juice and the red cup holds plastic beads.

**Target1:** The red cup empties through the colander.

**Target2:** The blue cup empties through the colander.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`red` ↔ `blue`) contrasting apple juice vs plastic beads in a colander; parent for `PF05e`.

### PF05e (skill=`mesh_sieve_and_filtration` | sub=`separating_liquids_from_solids` | `cups_juice_vs_beads_colander_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF05d` | parent=`PF05d`)

**Context1:** Tipped into a colander, the blue cup holds plastic beads and the red cup holds apple juice.

**Context2:** Tipped into a colander, the red cup holds plastic beads and the blue cup holds apple juice.

**Target1:** The red cup empties through the colander.

**Target2:** The blue cup empties through the colander.

Review: 17w / 17w; 7w / 7w. Strict mention-order twin of `PF05d`, preserving every word while naming the plastic beads cup first.

### PF05f (skill=`mesh_sieve_and_filtration` | sub=`separating_liquids_from_solids` | `water_vs_gravel_wire_mesh` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF05a` | parent=`PF05a`)

**Context1:** Water is poured by Sam onto a wire mesh screen over a bucket.

**Context2:** Gravel is poured by Sam onto a wire mesh screen over a bucket.

**Target1:** The bucket catches the pour.

**Target2:** The screen catches the pour.

Review: 13w / 13w; 5w / 5w. Matched passive-voice twin of `PF05a` holding targets fixed.

### PF05g (skill=`mesh_sieve_and_filtration` | sub=`separating_liquids_from_solids` | `black_coffee_vs_grounds_filter` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF05b` | parent=`PF05b`)

**Context1:** Nora tips black coffee into a coffee filter over a mug.

**Context2:** Nora tips dry coffee grounds into a coffee filter over a mug.

**Target1:** The load drains into the mug.

**Target2:** The load stays inside the filter.

Review: 11w / 12w; 6w / 6w. Matched target-synonym twin of `PF05b` holding contexts fixed.

### PF06a (skill=`mesh_sieve_and_filtration` | sub=`sifting_fine_from_coarse_dry_solids` | `flour_vs_dried_beans_sieve` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Eli shakes flour inside a kitchen sieve over a tray.

**Context2:** Eli shakes dried beans inside a kitchen sieve over a tray.

**Target1:** The batch drops onto the tray.

**Target2:** The batch stays in the sieve.

Review: 10w / 11w; 6w / 6w. Dry kitchen sifting baseline contrasting fine flour vs coarse dried beans; parent for `PF06e`.

### PF06b (skill=`mesh_sieve_and_filtration` | sub=`sifting_fine_from_coarse_dry_solids` | `dry_sand_vs_wood_chips_grate` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Tara sweeps dry sand across a wire mesh grate over a bin.

**Context2:** Tara sweeps wood chips across a wire mesh grate over a bin.

**Target1:** The pile settles into the bin.

**Target2:** The pile remains on the grate.

Review: 12w / 12w; 6w / 6w. Workshop sorting baseline contrasting dry sand vs wood chips with zero context negation; parent for `PF06f`.

### PF06c (skill=`mesh_sieve_and_filtration` | sub=`sifting_fine_from_coarse_dry_solids` | `chalk_dust_vs_gravel_grate` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Leo pushes a mound of chalk dust across a drain grate over a pan.

**Context2:** Leo pushes a mound of gravel across a drain grate over a pan.

**Target1:** The mound slips into the pan.

**Target2:** The mound stops on the grate.

Review: 14w / 13w; 6w / 6w. Street-work dry-sorting baseline contrasting fine chalk dust vs coarse gravel on a drain grate.

### PF06d (skill=`mesh_sieve_and_filtration` | sub=`sifting_fine_from_coarse_dry_solids` | `baskets_sugar_vs_lentils_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Shaken in strainer baskets, the tan basket holds powdered sugar and the gray basket holds dried lentils.

**Context2:** Shaken in strainer baskets, the gray basket holds powdered sugar and the tan basket holds dried lentils.

**Target1:** The tan basket empties below.

**Target2:** The gray basket empties below.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`tan` ↔ `gray`) contrasting powdered sugar vs dried lentils; parent for `PF06g`.

### PF06e (skill=`mesh_sieve_and_filtration` | sub=`sifting_fine_from_coarse_dry_solids` | `flour_vs_dried_beans_sieve` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance` | matched=`PF06a` | parent=`PF06a`)

**Context1:** Eli taps flour in a kitchen sieve above a tray.

**Context2:** Eli taps dried beans in a kitchen sieve above a tray.

**Target1:** The batch drops onto the tray.

**Target2:** The batch stays in the sieve.

Review: 10w / 11w; 6w / 6w. Matched synonym-predicate twin of `PF06a` holding targets fixed.

### PF06f (skill=`mesh_sieve_and_filtration` | sub=`sifting_fine_from_coarse_dry_solids` | `dry_sand_vs_wood_chips_grate` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:7/7 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`granular` | material_evidence=`named_substance` | matched=`PF06b` | parent=`PF06b`)

**Context1:** Tara sweeps dry sand across a wire mesh grate over a bin.

**Context2:** Tara sweeps wood chips across a wire mesh grate over a bin.

**Target1:** The grate does not block the pile.

**Target2:** The bin does not catch the pile.

Review: 12w / 12w; 7w / 7w. Matched negated-target twin of `PF06b` with zero negation in contexts.

### PF06g (skill=`mesh_sieve_and_filtration` | sub=`sifting_fine_from_coarse_dry_solids` | `baskets_sugar_vs_lentils_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance` | matched=`PF06d` | parent=`PF06d`)

**Context1:** Shaken in strainer baskets, the tan basket holds powdered sugar and the gray basket holds dried lentils.

**Context2:** Shaken in strainer baskets, the gray basket holds powdered sugar and the tan basket holds dried lentils.

**Target1:** The gray basket retains its load.

**Target2:** The tan basket retains its load.

Review: 17w / 17w; 6w / 6w. Matched target-polarity converse of `PF06d` querying the retained basket on identical contexts.

### PF07a (skill=`mesh_sieve_and_filtration` | sub=`matching_filter_fineness_to_particles` | `muddy_water_filter_vs_mesh` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen pours muddy water through a coffee filter into a jar.

**Context2:** Owen pours muddy water through wire mesh into a jar.

**Target1:** Grit stays trapped above the jar.

**Target2:** Grit slips down into the jar.

Review: 11w / 10w; 6w / 6w. Fine-filter vs open-mesh baseline on muddy water; parent for `PF07e`.

### PF07b (skill=`mesh_sieve_and_filtration` | sub=`matching_filter_fineness_to_particles` | `table_salt_cotton_vs_burlap` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ben dumps table salt onto cotton cloth taped across a bowl.

**Context2:** Ben dumps table salt onto burlap taped across a bowl.

**Target1:** Salt catches on the top.

**Target2:** Salt trickles into the bowl.

Review: 11w / 10w; 5w / 5w. Tight cotton cloth vs open-weave burlap on table salt with zero context negation; parent for `PF07f`.

### PF07c (skill=`mesh_sieve_and_filtration` | sub=`matching_filter_fineness_to_particles` | `cornstarch_paper_towel_vs_cheesecloth` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ava shakes cornstarch over paper towel laid across a plate.

**Context2:** Ava shakes cornstarch over cheesecloth laid across a plate.

**Target1:** The plate remains clean below.

**Target2:** Cornstarch coats the plate below.

Review: 10w / 9w; 5w / 5w. Household powder filtration contrasting dense paper towel vs open cheesecloth; parent for past-tense `PF07g`.

### PF07d (skill=`mesh_sieve_and_filtration` | sub=`matching_filter_fineness_to_particles` | `sacks_flour_canvas_vs_burlap_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Loaded with flour on a cart, the green sack is canvas and the gold sack is burlap.

**Context2:** Loaded with flour on a cart, the gold sack is canvas and the green sack is burlap.

**Target1:** The gold sack leaks flour.

**Target2:** The green sack leaks flour.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`green` ↔ `gold`) contrasting tight canvas vs open-weave burlap flour sacks; parent for `PF07h`.

### PF07e (skill=`mesh_sieve_and_filtration` | sub=`matching_filter_fineness_to_particles` | `muddy_water_filter_vs_mesh` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF07a` | parent=`PF07a`)

**Context1:** Owen tips muddy water across a coffee filter over a jar.

**Context2:** Owen tips muddy water across wire mesh over a jar.

**Target1:** Grit stays trapped above the jar.

**Target2:** Grit slips down into the jar.

Review: 11w / 10w; 6w / 6w. Matched synonym-predicate twin of `PF07a` holding targets fixed.

### PF07f (skill=`mesh_sieve_and_filtration` | sub=`matching_filter_fineness_to_particles` | `table_salt_cotton_vs_burlap` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/5 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF07b` | parent=`PF07b`)

**Context1:** Ben dumps table salt onto cotton cloth taped across a bowl.

**Context2:** Ben dumps table salt onto burlap taped across a bowl.

**Target1:** Salt does not pass through.

**Target2:** Salt does not stay above.

Review: 11w / 10w; 5w / 5w. Matched negated-target twin of `PF07b` with zero negation in contexts.

### PF07g (skill=`mesh_sieve_and_filtration` | sub=`matching_filter_fineness_to_particles` | `cornstarch_paper_towel_vs_cheesecloth` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/5 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF07c` | parent=`PF07c`)

**Context1:** Ava shook cornstarch over paper towel laid across a plate.

**Context2:** Ava shook cornstarch over cheesecloth laid across a plate.

**Target1:** The plate remained clean below.

**Target2:** Cornstarch coated the plate below.

Review: 10w / 9w; 5w / 5w. Matched past-tense twin of `PF07c`.

### PF07h (skill=`mesh_sieve_and_filtration` | sub=`matching_filter_fineness_to_particles` | `sacks_flour_canvas_vs_burlap_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF07d` | parent=`PF07d`)

**Context1:** Loaded with flour on a cart, the green sack is canvas and the gold sack is burlap.

**Context2:** Loaded with flour on a cart, the gold sack is canvas and the green sack is burlap.

**Target1:** The green sack holds flour.

**Target2:** The gold sack holds flour.

Review: 17w / 17w; 5w / 5w. Matched target-polarity converse of `PF07d` querying the canvas sack on identical contexts.

### PF08a (skill=`mesh_sieve_and_filtration` | sub=`reverse_sieve_or_filter_diagnosis` | `sifter_flour_vs_beans_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:4/5 | tier=`simple_baseline` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance`)

**Context1:** Shaken in a kitchen sifter, the scoop drops straight into the bowl below.

**Context2:** Shaken in a kitchen sifter, the scoop stays trapped inside the sifter.

**Target1:** The scoop holds flour.

**Target2:** The scoop holds dried beans.

Review: 13w / 12w; 4w / 5w. Reverse substance diagnosis from kitchen sifter pass-through; parent for `PF08f`.

### PF08b (skill=`mesh_sieve_and_filtration` | sub=`reverse_sieve_or_filter_diagnosis` | `muddy_water_liner_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:6/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Muddy water poured through a liner drips clear while grit coats the top.

**Context2:** Muddy water poured through a liner drips murky with grit mixed inside.

**Target1:** The liner uses a coffee filter.

**Target2:** The liner uses wire mesh.

Review: 13w / 12w; 6w / 5w. Reverse filter diagnosis from filtrate clarity; parent for past-tense `PF08g`.

### PF08c (skill=`mesh_sieve_and_filtration` | sub=`reverse_sieve_or_filter_diagnosis` | `screen_openings_fine_grains_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`porous_solid` | material_evidence=`anonymous_substance`)

**Context1:** Rattled with fine dry grains, a screen lets every grain drop into the bin.

**Context2:** Rattled with fine dry grains, a screen traps every grain on the top.

**Target1:** The screen has wide openings.

**Target2:** The screen has tiny openings.

Review: 14w / 13w; 5w / 5w. Anonymous-substance reverse diagnostic inferring screen opening size from fine-grain retention.

### PF08d (skill=`mesh_sieve_and_filtration` | sub=`reverse_sieve_or_filter_diagnosis` | `garden_screen_piles_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:7/7 | tier=`binding_control` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`anonymous_substance`)

**Context1:** Scooped onto a garden screen, the brown pile drops through while the gray pile stays on top.

**Context2:** Scooped onto a garden screen, the gray pile drops through while the brown pile stays on top.

**Target1:** The brown pile consists of finer grains.

**Target2:** The gray pile consists of finer grains.

Review: 17w / 17w; 7w / 7w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `PF08e`.

### PF08e (skill=`mesh_sieve_and_filtration` | sub=`reverse_sieve_or_filter_diagnosis` | `garden_screen_piles_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:7/7 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`granular` | material_evidence=`anonymous_substance` | matched=`PF08d` | parent=`PF08d`)

**Context1:** Scooped onto a garden screen, the gray pile stays on top while the brown pile drops through.

**Context2:** Scooped onto a garden screen, the brown pile stays on top while the gray pile drops through.

**Target1:** The brown pile consists of finer grains.

**Target2:** The gray pile consists of finer grains.

Review: 17w / 17w; 7w / 7w. Strict mention-order twin of `PF08d`, preserving every word while naming the retained pile first.

### PF08f (skill=`mesh_sieve_and_filtration` | sub=`reverse_sieve_or_filter_diagnosis` | `sifter_flour_vs_beans_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:4/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`granular` | material_evidence=`named_substance` | matched=`PF08a` | parent=`PF08a`)

**Context1:** Shaken in a kitchen sifter, the scoop drops straight into the bowl below.

**Context2:** Shaken in a kitchen sifter, the scoop stays trapped inside the sifter.

**Target1:** Flour fills the scoop.

**Target2:** Dried beans fill the scoop.

Review: 13w / 12w; 4w / 5w. Matched target-synonym twin of `PF08a` holding contexts fixed.

### PF08g (skill=`mesh_sieve_and_filtration` | sub=`reverse_sieve_or_filter_diagnosis` | `muddy_water_liner_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:6/5 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF08b` | parent=`PF08b`)

**Context1:** Muddy water poured through a liner dripped clear while grit coated the top.

**Context2:** Muddy water poured through a liner dripped murky with grit mixed inside.

**Target1:** The liner used a coffee filter.

**Target2:** The liner used wire mesh.

Review: 13w / 12w; 6w / 5w. Matched past-tense twin of `PF08b`.

### PF09a (skill=`airtight_vs_breathable_barriers` | sub=`holding_inflated_air_and_gas` | `rubber_vs_cotton_cloth_pouch` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:4/4 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sam blows breath into a rubber pouch and pinches the neck shut.

**Context2:** Sam blows breath into a cotton cloth pouch and pinches the neck shut.

**Target1:** The pouch stays inflated.

**Target2:** The pouch quickly deflates.

Review: 12w / 13w; 4w / 4w. Pressurized breath containment contrasting airtight rubber vs breathable cotton cloth; parent for passive `PF09f`.

### PF09b (skill=`airtight_vs_breathable_barriers` | sub=`holding_inflated_air_and_gas` | `rubber_vs_burlap_sleeve_pump` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya pumps air into a rubber sleeve clamped shut at the far end.

**Context2:** Maya pumps air into a burlap sleeve clamped shut at the far end.

**Target1:** The sleeve grows firm.

**Target2:** The sleeve remains limp.

Review: 13w / 13w; 4w / 4w. Workshop pump baseline contrasting airtight rubber vs porous burlap sleeve; parent for `PF09g`.

### PF09c (skill=`airtight_vs_breathable_barriers` | sub=`holding_inflated_air_and_gas` | `vinyl_tarp_vs_felt_cushion` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Owen fills a vinyl tarp cushion with air and latches the valve.

**Context2:** Owen fills a felt cushion with air and latches the valve.

**Target1:** The cushion holds its air.

**Target2:** The cushion loses its air.

Review: 12w / 11w; 5w / 5w. Camp air-cushion baseline contrasting airtight vinyl tarp vs breathable felt.

### PF09d (skill=`airtight_vs_breathable_barriers` | sub=`holding_inflated_air_and_gas` | `bags_silicone_vs_cheesecloth_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Pumped with air at a stand, the red bag is silicone and the blue bag is cheesecloth.

**Context2:** Pumped with air at a stand, the blue bag is silicone and the red bag is cheesecloth.

**Target1:** The red bag keeps its air.

**Target2:** The blue bag keeps its air.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`red` ↔ `blue`) contrasting silicone vs cheesecloth air bags; parent for `PF09e`.

### PF09e (skill=`airtight_vs_breathable_barriers` | sub=`holding_inflated_air_and_gas` | `bags_silicone_vs_cheesecloth_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF09d` | parent=`PF09d`)

**Context1:** Pumped with air at a stand, the blue bag is cheesecloth and the red bag is silicone.

**Context2:** Pumped with air at a stand, the red bag is cheesecloth and the blue bag is silicone.

**Target1:** The red bag keeps its air.

**Target2:** The blue bag keeps its air.

Review: 17w / 17w; 6w / 6w. Strict mention-order twin of `PF09d`, preserving every word while naming the cheesecloth bag first.

### PF09f (skill=`airtight_vs_breathable_barriers` | sub=`holding_inflated_air_and_gas` | `rubber_vs_cotton_cloth_pouch` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/15, T:4/4 | control=`context_voice` | context_voice=`passive` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF09a` | parent=`PF09a`)

**Context1:** Breath is blown by Sam into a rubber pouch with its neck pinched shut.

**Context2:** Breath is blown by Sam into a cotton cloth pouch with its neck pinched shut.

**Target1:** The pouch stays inflated.

**Target2:** The pouch quickly deflates.

Review: 14w / 15w; 4w / 4w. Matched passive-voice twin of `PF09a` holding targets fixed.

### PF09g (skill=`airtight_vs_breathable_barriers` | sub=`holding_inflated_air_and_gas` | `rubber_vs_burlap_sleeve_pump` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF09b` | parent=`PF09b`)

**Context1:** Maya pumps air into a rubber sleeve clamped shut at the far end.

**Context2:** Maya pumps air into a burlap sleeve clamped shut at the far end.

**Target1:** Air builds up inside.

**Target2:** Air leaks right out.

Review: 13w / 13w; 4w / 4w. Matched target-synonym twin of `PF09b` holding contexts fixed.

### PF10a (skill=`airtight_vs_breathable_barriers` | sub=`blocking_airflow_and_smoke` | `plastic_wrap_vs_cotton_tube_breath` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Leo blows breath down a tube fitted with plastic wrap at the end.

**Context2:** Leo blows breath down a tube fitted with cotton cloth at the end.

**Target1:** Breath stops at the end.

**Target2:** Breath passes through the end.

Review: 13w / 13w; 5w / 5w. Open-path airflow baseline contrasting plastic wrap vs cotton cloth; parent for `PF10e`.

### PF10b (skill=`airtight_vs_breathable_barriers` | sub=`blocking_airflow_and_smoke` | `vinyl_tarp_vs_cheesecloth_smoke` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Campfire smoke drifts against a tent flap made of vinyl tarp.

**Context2:** Campfire smoke drifts against a tent flap made of cheesecloth.

**Target1:** Smoke stays outside the tent.

**Target2:** Smoke enters the tent.

Review: 11w / 10w; 5w / 4w. Campfire smoke barrier baseline contrasting vinyl tarp vs cheesecloth with zero context negation; parent for `PF10f`.

### PF10c (skill=`airtight_vs_breathable_barriers` | sub=`blocking_airflow_and_smoke` | `glass_vs_wire_mesh_exhaust` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/11, T:5/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Bus exhaust drifts toward a booth window made of glass.

**Context2:** Bus exhaust drifts toward a booth window made of wire mesh.

**Target1:** The window blocks the exhaust.

**Target2:** The window admits the exhaust.

Review: 10w / 11w; 5w / 5w. Transit-booth exhaust contrast between solid glass vs open wire mesh.

### PF10d (skill=`airtight_vs_breathable_barriers` | sub=`blocking_airflow_and_smoke` | `shutters_plastic_vs_mesh_fog_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** In thick dock fog, the tan shutter is hard plastic and the gray shutter is wire mesh.

**Context2:** In thick dock fog, the gray shutter is hard plastic and the tan shutter is wire mesh.

**Target1:** Fog seeps past the gray shutter.

**Target2:** Fog seeps past the tan shutter.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting hard plastic vs wire mesh dock shutters; parent for `PF10g`.

### PF10e (skill=`airtight_vs_breathable_barriers` | sub=`blocking_airflow_and_smoke` | `plastic_wrap_vs_cotton_tube_breath` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`PF10a` | parent=`PF10a`)

**Context1:** Leo puffs breath into a tube covered by plastic wrap at the end.

**Context2:** Leo puffs breath into a tube covered by cotton cloth at the end.

**Target1:** Breath stops at the end.

**Target2:** Breath passes through the end.

Review: 13w / 13w; 5w / 5w. Matched synonym-predicate twin of `PF10a` holding targets fixed.

### PF10f (skill=`airtight_vs_breathable_barriers` | sub=`blocking_airflow_and_smoke` | `vinyl_tarp_vs_cheesecloth_smoke` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF10b` | parent=`PF10b`)

**Context1:** Campfire smoke drifts against a tent flap made of vinyl tarp.

**Context2:** Campfire smoke drifts against a tent flap made of cheesecloth.

**Target1:** Smoke does not enter the tent.

**Target2:** The flap does not block smoke.

Review: 11w / 10w; 6w / 6w. Matched negated-target twin of `PF10b` with zero negation in contexts.

### PF10g (skill=`airtight_vs_breathable_barriers` | sub=`blocking_airflow_and_smoke` | `shutters_plastic_vs_mesh_fog_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF10d` | parent=`PF10d`)

**Context1:** In thick dock fog, the tan shutter is hard plastic and the gray shutter is wire mesh.

**Context2:** In thick dock fog, the gray shutter is hard plastic and the tan shutter is wire mesh.

**Target1:** The tan shutter shuts out fog.

**Target2:** The gray shutter shuts out fog.

Review: 17w / 17w; 6w / 6w. Matched target-polarity converse of `PF10d` querying the hard plastic shutter on identical contexts.

### PF11a (skill=`airtight_vs_breathable_barriers` | sub=`trapping_odors_and_vapors` | `foil_vs_paper_towel_aroma` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nora covers a pot of spiced stew tightly with aluminum foil.

**Context2:** Nora covers a pot of spiced stew tightly with paper towel.

**Target1:** Cooking aroma stays inside the pot.

**Target2:** Cooking aroma escapes from the pot.

Review: 11w / 11w; 6w / 6w. Kitchen aroma containment contrasting aluminum foil vs paper towel; parent for `PF11e`.

### PF11b (skill=`airtight_vs_breathable_barriers` | sub=`trapping_odors_and_vapors` | `plastic_wrap_vs_tissue_mint` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Ava folds a minty soap bar snug inside plastic wrap.

**Context2:** Ava folds a minty soap bar snug inside tissue paper.

**Target1:** Mint scent remains inside the wrap.

**Target2:** Mint scent spreads beyond the wrap.

Review: 10w / 10w; 6w / 6w. Scent-barrier baseline contrasting plastic wrap vs tissue paper with zero context negation; parent for `PF11f`.

### PF11c (skill=`airtight_vs_breathable_barriers` | sub=`trapping_odors_and_vapors` | `silicone_vs_coffee_filter_vapor` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ben presses a silicone lid snugly onto a steaming camp mug.

**Context2:** Ben presses a coffee filter snugly onto a steaming camp mug.

**Target1:** Water vapor collects under the top.

**Target2:** Water vapor rises through the top.

Review: 11w / 11w; 6w / 6w. Steam-containment contrast between silicone lid vs porous coffee filter; parent for past-tense `PF11g`.

### PF11d (skill=`airtight_vs_breathable_barriers` | sub=`trapping_odors_and_vapors` | `canisters_glass_vs_cardboard_perfume_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Holding perfume vapor on a shelf, the green canister is glass and the gold canister is cardboard.

**Context2:** Holding perfume vapor on a shelf, the gold canister is glass and the green canister is cardboard.

**Target1:** The gold canister leaks perfume vapor.

**Target2:** The green canister leaks perfume vapor.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`green` ↔ `gold`) contrasting glass vs cardboard canisters; parent for `PF11h`.

### PF11e (skill=`airtight_vs_breathable_barriers` | sub=`trapping_odors_and_vapors` | `foil_vs_paper_towel_aroma` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF11a` | parent=`PF11a`)

**Context1:** Nora wraps a pot of spiced stew closely in aluminum foil.

**Context2:** Nora wraps a pot of spiced stew closely in paper towel.

**Target1:** Cooking aroma stays inside the pot.

**Target2:** Cooking aroma escapes from the pot.

Review: 11w / 11w; 6w / 6w. Matched synonym-predicate twin of `PF11a` holding targets fixed.

### PF11f (skill=`airtight_vs_breathable_barriers` | sub=`trapping_odors_and_vapors` | `plastic_wrap_vs_tissue_mint` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`PF11b` | parent=`PF11b`)

**Context1:** Ava folds a minty soap bar snug inside plastic wrap.

**Context2:** Ava folds a minty soap bar snug inside tissue paper.

**Target1:** Mint scent does not leak out.

**Target2:** The wrap does not trap scent.

Review: 10w / 10w; 6w / 6w. Matched negated-target twin of `PF11b` with zero negation in contexts.

### PF11g (skill=`airtight_vs_breathable_barriers` | sub=`trapping_odors_and_vapors` | `silicone_vs_coffee_filter_vapor` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF11c` | parent=`PF11c`)

**Context1:** Ben pressed a silicone lid snugly onto a steaming camp mug.

**Context2:** Ben pressed a coffee filter snugly onto a steaming camp mug.

**Target1:** Water vapor collected under the top.

**Target2:** Water vapor rose through the top.

Review: 11w / 11w; 6w / 6w. Matched past-tense twin of `PF11c`.

### PF11h (skill=`airtight_vs_breathable_barriers` | sub=`trapping_odors_and_vapors` | `canisters_glass_vs_cardboard_perfume_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF11d` | parent=`PF11d`)

**Context1:** Holding perfume vapor on a shelf, the green canister is glass and the gold canister is cardboard.

**Context2:** Holding perfume vapor on a shelf, the gold canister is glass and the green canister is cardboard.

**Target1:** The green canister traps perfume vapor.

**Target2:** The gold canister traps perfume vapor.

Review: 17w / 17w; 6w / 6w. Matched target-polarity converse of `PF11d` querying the glass canister on identical contexts.

### PF12a (skill=`airtight_vs_breathable_barriers` | sub=`reverse_airtight_or_breathable` | `pouch_rubber_vs_cotton_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:5/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Blown full of breath and pinched shut, a pouch stays plump with air.

**Context2:** Blown full of breath and pinched shut, a pouch loses air through its sides.

**Target1:** The pouch consists of rubber.

**Target2:** The pouch consists of cotton cloth.

Review: 13w / 14w; 5w / 6w. Reverse material diagnosis from air retention vs leakage; parent for `PF12f`.

### PF12b (skill=`airtight_vs_breathable_barriers` | sub=`reverse_airtight_or_breathable` | `lunchbox_foil_vs_towel_aroma_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tucked snug over a lunchbox of spiced stew, a sheet locks the cooking aroma inside.

**Context2:** Tucked snug over a lunchbox of spiced stew, a sheet lets the cooking aroma escape.

**Target1:** The sheet uses aluminum foil.

**Target2:** The sheet uses paper towel.

Review: 15w / 15w; 5w / 5w. Reverse wrap diagnosis from cooking aroma containment; parent for past-tense `PF12g`.

### PF12c (skill=`airtight_vs_breathable_barriers` | sub=`reverse_airtight_or_breathable` | `jar_perfume_vapor_cover_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/14, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`anonymous_substance`)

**Context1:** Fastened over a jar of perfume vapor, a cover keeps the scent locked in.

**Context2:** Fastened over a jar of perfume vapor, a cover lets the scent drift out.

**Target1:** The cover is airtight.

**Target2:** The cover is breathable.

Review: 14w / 14w; 4w / 4w. Anonymous-substance reverse diagnostic on vapor-trapping vs breathable jar cover.

### PF12d (skill=`airtight_vs_breathable_barriers` | sub=`reverse_airtight_or_breathable` | `curtains_smoke_airflow_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Downwind of campfire smoke, the brown curtain blocks every wisp while the gray curtain lets smoke pass.

**Context2:** Downwind of campfire smoke, the gray curtain blocks every wisp while the brown curtain lets smoke pass.

**Target1:** The brown curtain stops airflow.

**Target2:** The gray curtain stops airflow.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `PF12e`.

### PF12e (skill=`airtight_vs_breathable_barriers` | sub=`reverse_airtight_or_breathable` | `curtains_smoke_airflow_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`nature` | matter_class=`cross_class` | material_evidence=`anonymous_substance` | matched=`PF12d` | parent=`PF12d`)

**Context1:** Downwind of campfire smoke, the gray curtain lets smoke pass while the brown curtain blocks every wisp.

**Context2:** Downwind of campfire smoke, the brown curtain lets smoke pass while the gray curtain blocks every wisp.

**Target1:** The brown curtain stops airflow.

**Target2:** The gray curtain stops airflow.

Review: 17w / 17w; 5w / 5w. Strict mention-order twin of `PF12d`, preserving every word while naming the breathable curtain first.

### PF12f (skill=`airtight_vs_breathable_barriers` | sub=`reverse_airtight_or_breathable` | `pouch_rubber_vs_cotton_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:4/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF12a` | parent=`PF12a`)

**Context1:** Blown full of breath and pinched shut, a pouch stays plump with air.

**Context2:** Blown full of breath and pinched shut, a pouch loses air through its sides.

**Target1:** Rubber forms the pouch.

**Target2:** Cotton cloth forms the pouch.

Review: 13w / 14w; 4w / 5w. Matched target-synonym twin of `PF12a` holding contexts fixed.

### PF12g (skill=`airtight_vs_breathable_barriers` | sub=`reverse_airtight_or_breathable` | `lunchbox_foil_vs_towel_aroma_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF12b` | parent=`PF12b`)

**Context1:** Tucked snug over a lunchbox of spiced stew, a sheet locked the cooking aroma inside.

**Context2:** Tucked snug over a lunchbox of spiced stew, a sheet let the cooking aroma escape.

**Target1:** The sheet used aluminum foil.

**Target2:** The sheet used paper towel.

Review: 15w / 15w; 5w / 5w. Matched past-tense twin of `PF12b`.

### PF13a (skill=`permeability_and_containment_dissociation` | sub=`rigid_and_heavy_vs_waterproof` | `tray_absorb_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`PF13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`PF13b`)

**Context1:** Filled with water, the red tray is thin cardboard and the blue tray is thick glass.

**Context2:** Filled with water, the blue tray is thin cardboard and the red tray is thick glass.

**Target1:** The red tray absorbs water.

**Target2:** The blue tray absorbs water.

Review: 16w / 16w; 5w / 5w. Grid `PF13` aligned cell (`thin` aligns with absorbing, `thick` with blocking), correct entity first; parent for `PF13e`.

### PF13b (skill=`permeability_and_containment_dissociation` | sub=`rigid_and_heavy_vs_waterproof` | `tray_absorb_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`PF13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`PF13a`)

**Context1:** Filled with water, the red tray is thick unglazed clay and the blue tray is thin aluminum foil.

**Context2:** Filled with water, the blue tray is thick unglazed clay and the red tray is thin aluminum foil.

**Target1:** The red tray absorbs water.

**Target2:** The blue tray absorbs water.

Review: 18w / 18w; 5w / 5w. Grid `PF13` conflicting cell (`thick` conflicts with absorbing, `thin` with blocking), correct entity first; parent for `PF13f`.

### PF13c (skill=`permeability_and_containment_dissociation` | sub=`rigid_and_heavy_vs_waterproof` | `heavy_brick_vs_thin_foil_rain` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Rain hits a heavy brick sitting on a porch step.

**Context2:** Rain hits thin aluminum foil sitting on a porch step.

**Target1:** Moisture soaks into the surface.

**Target2:** Moisture stays on the surface.

Review: 10w / 10w; 5w / 5w. Single-entity conflicting dissociation contrasting heavy porous brick vs thin aluminum foil; parent for passive `PF13g`.

### PF13d (skill=`permeability_and_containment_dissociation` | sub=`rigid_and_heavy_vs_waterproof` | `sandstone_vs_thin_rubber_coaster` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Sam drips water onto a hard sandstone coaster.

**Context2:** Sam drips water onto a thin rubber coaster.

**Target1:** Water sinks into the coaster.

**Target2:** Water pools on the coaster.

Review: 8w / 8w; 5w / 5w. Single-entity conflicting dissociation contrasting hard porous sandstone vs thin rubber; parent for `PF13h`.

### PF13e (skill=`permeability_and_containment_dissociation` | sub=`rigid_and_heavy_vs_waterproof` | `tray_absorb_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`PF13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`PF13a` | parent=`PF13a`)

**Context1:** Filled with water, the blue tray is thick glass and the red tray is thin cardboard.

**Context2:** Filled with water, the red tray is thick glass and the blue tray is thin cardboard.

**Target1:** The red tray absorbs water.

**Target2:** The blue tray absorbs water.

Review: 16w / 16w; 5w / 5w. Grid `PF13` aligned mention-order twin of `PF13a`, preserving every word while naming thin cardboard second.

### PF13f (skill=`permeability_and_containment_dissociation` | sub=`rigid_and_heavy_vs_waterproof` | `tray_absorb_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`PF13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`PF13b` | parent=`PF13b`)

**Context1:** Filled with water, the blue tray is thin aluminum foil and the red tray is thick unglazed clay.

**Context2:** Filled with water, the red tray is thin aluminum foil and the blue tray is thick unglazed clay.

**Target1:** The red tray absorbs water.

**Target2:** The blue tray absorbs water.

Review: 18w / 18w; 5w / 5w. Grid `PF13` conflicting mention-order twin of `PF13b`, preserving every word while naming thick unglazed clay second.

### PF13g (skill=`permeability_and_containment_dissociation` | sub=`rigid_and_heavy_vs_waterproof` | `heavy_brick_vs_thin_foil_rain` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF13c` | parent=`PF13c`)

**Context1:** A heavy brick sitting on a porch step is hit by rain.

**Context2:** Thin aluminum foil sitting on a porch step is hit by rain.

**Target1:** Moisture soaks into the surface.

**Target2:** Moisture stays on the surface.

Review: 12w / 12w; 5w / 5w. Matched passive-voice twin of `PF13c` holding targets fixed.

### PF13h (skill=`permeability_and_containment_dissociation` | sub=`rigid_and_heavy_vs_waterproof` | `sandstone_vs_thin_rubber_coaster` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:8/8, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF13d` | parent=`PF13d`)

**Context1:** Sam pours water over a hard sandstone coaster.

**Context2:** Sam pours water over a thin rubber coaster.

**Target1:** Water sinks into the coaster.

**Target2:** Water pools on the coaster.

Review: 8w / 8w; 5w / 5w. Matched synonym-predicate twin of `PF13d` holding targets fixed.

### PF14a (skill=`permeability_and_containment_dissociation` | sub=`thick_soft_layers_vs_thin_film` | `thick_felt_vs_thin_plastic_wrap_water` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:6/7, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Maya splashes water onto thick felt.

**Context2:** Maya splashes water onto thin plastic wrap.

**Target1:** Water soaks into the material.

**Target2:** Water stays on the surface.

Review: 6w / 7w; 5w / 5w. Direct single-entity thickness dissociation contrasting thick felt vs thin plastic wrap; parent for `PF14e`.

### PF14b (skill=`permeability_and_containment_dissociation` | sub=`thick_soft_layers_vs_thin_film` | `thick_sponge_vs_thin_rubber_breath` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/12, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Leo covers a tube end with a thick foam sponge and blows breath in.

**Context2:** Leo covers a tube end with thin rubber and blows breath in.

**Target1:** Breath passes through the end.

**Target2:** Breath stops at the end.

Review: 14w / 12w; 5w / 5w. Airflow thickness dissociation contrasting thick foam sponge vs thin rubber with zero context negation; parent for `PF14f`.

### PF14c (skill=`permeability_and_containment_dissociation` | sub=`thick_soft_layers_vs_thin_film` | `thick_cotton_vs_thin_tarp_bench` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Rain falls onto thick cotton cloth spread over a bench.

**Context2:** Rain falls onto thin vinyl tarp spread over a bench.

**Target1:** The bench gets wet underneath.

**Target2:** The bench remains dry underneath.

Review: 10w / 10w; 5w / 5w. Outdoor rain thickness dissociation contrasting thick cotton cloth vs thin vinyl tarp; parent for past-tense `PF14h`.

### PF14d (skill=`permeability_and_containment_dissociation` | sub=`thick_soft_layers_vs_thin_film` | `wraps_thick_burlap_vs_thin_foil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Over stew at a stall, the tan wrap is thick burlap and the gray wrap is thin aluminum foil.

**Context2:** Over stew at a stall, the gray wrap is thick burlap and the tan wrap is thin aluminum foil.

**Target1:** Cooking aroma escapes the tan wrap.

**Target2:** Cooking aroma escapes the gray wrap.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting thick burlap vs thin aluminum foil over stew; parent for `PF14g`.

### PF14e (skill=`permeability_and_containment_dissociation` | sub=`thick_soft_layers_vs_thin_film` | `thick_felt_vs_thin_plastic_wrap_water` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:6/7, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF14a` | parent=`PF14a`)

**Context1:** Maya splashes water onto thick felt.

**Context2:** Maya splashes water onto thin plastic wrap.

**Target1:** The material draws water in.

**Target2:** The surface holds water outside.

Review: 6w / 7w; 5w / 5w. Matched target-synonym twin of `PF14a` holding contexts fixed.

### PF14f (skill=`permeability_and_containment_dissociation` | sub=`thick_soft_layers_vs_thin_film` | `thick_sponge_vs_thin_rubber_breath` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/12, T:5/5 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF14b` | parent=`PF14b`)

**Context1:** Leo covers a tube end with a thick foam sponge and blows breath in.

**Context2:** Leo covers a tube end with thin rubber and blows breath in.

**Target1:** Breath does not stop inside.

**Target2:** Breath does not pass through.

Review: 14w / 12w; 5w / 5w. Matched negated-target twin of `PF14b` with zero negation in contexts.

### PF14g (skill=`permeability_and_containment_dissociation` | sub=`thick_soft_layers_vs_thin_film` | `wraps_thick_burlap_vs_thin_foil_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF14d` | parent=`PF14d`)

**Context1:** Over stew at a stall, the tan wrap is thick burlap and the gray wrap is thin aluminum foil.

**Context2:** Over stew at a stall, the gray wrap is thick burlap and the tan wrap is thin aluminum foil.

**Target1:** The gray wrap traps cooking aroma.

**Target2:** The tan wrap traps cooking aroma.

Review: 19w / 19w; 6w / 6w. Matched target-polarity converse of `PF14d` querying thin aluminum foil on identical contexts.

### PF14h (skill=`permeability_and_containment_dissociation` | sub=`thick_soft_layers_vs_thin_film` | `thick_cotton_vs_thin_tarp_bench` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/5 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`PF14c` | parent=`PF14c`)

**Context1:** Rain fell onto thick cotton cloth spread over a bench.

**Context2:** Rain fell onto thin vinyl tarp spread over a bench.

**Target1:** The bench got wet underneath.

**Target2:** The bench remained dry underneath.

Review: 10w / 10w; 5w / 5w. Matched past-tense twin of `PF14c`.

### PF15a (skill=`permeability_and_containment_dissociation` | sub=`holding_fine_solids_vs_blocking_fluids` | `cotton_vs_rubber_flour_then_water` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A cotton cloth pouch holds flour inside, then Sam pours water in.

**Context2:** A rubber pouch holds flour inside, then Sam pours water in.

**Target1:** Water seeps through the pouch.

**Target2:** Water stays inside the pouch.

Review: 12w / 11w; 5w / 5w. Cross-phase dissociation contrasting flour-holding cotton cloth vs rubber poured with water; parent for `PF15e`.

### PF15b (skill=`permeability_and_containment_dissociation` | sub=`holding_fine_solids_vs_blocking_fluids` | `filter_vs_foil_salt_then_vapor` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A coffee filter holds table salt, then Maya stretches it over a steaming pot.

**Context2:** Aluminum foil holds table salt, then Maya stretches it over a steaming pot.

**Target1:** Water vapor passes through the top.

**Target2:** Water vapor collects under the top.

Review: 14w / 13w; 6w / 6w. Cross-phase dissociation contrasting salt-holding coffee filter vs aluminum foil over steam with zero context negation; parent for `PF15f`.

### PF15c (skill=`permeability_and_containment_dissociation` | sub=`holding_fine_solids_vs_blocking_fluids` | `towel_vs_wrap_cornstarch_then_oil` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Paper towel holds dry cornstarch, then Owen drips cooking oil onto it.

**Context2:** Plastic wrap holds dry cornstarch, then Owen drips cooking oil onto it.

**Target1:** Oil bleeds through underneath.

**Target2:** Oil pools on top.

Review: 12w / 12w; 4w / 4w. Cross-phase dissociation contrasting cornstarch-holding paper towel vs plastic wrap under cooking oil; parent for past-tense `PF15g`.

### PF15d (skill=`permeability_and_containment_dissociation` | sub=`holding_fine_solids_vs_blocking_fluids` | `bags_canvas_vs_silicone_soda_air_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** After holding baking soda, pumped with air, the green bag is canvas and the gold bag is silicone.

**Context2:** After holding baking soda, pumped with air, the gold bag is canvas and the green bag is silicone.

**Target1:** The gold bag holds its air.

**Target2:** The green bag holds its air.

Review: 18w / 18w; 6w / 6w. Exact word-bag swap (`green` ↔ `gold`) contrasting baking-soda-holding canvas vs silicone bags pumped with air.

### PF15e (skill=`permeability_and_containment_dissociation` | sub=`holding_fine_solids_vs_blocking_fluids` | `cotton_vs_rubber_flour_then_water` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF15a` | parent=`PF15a`)

**Context1:** A cotton cloth pouch keeps flour inside, then Sam tips water in.

**Context2:** A rubber pouch keeps flour inside, then Sam tips water in.

**Target1:** Water seeps through the pouch.

**Target2:** Water stays inside the pouch.

Review: 12w / 11w; 5w / 5w. Matched synonym-predicate twin of `PF15a` holding targets fixed.

### PF15f (skill=`permeability_and_containment_dissociation` | sub=`holding_fine_solids_vs_blocking_fluids` | `filter_vs_foil_salt_then_vapor` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/13, T:6/5 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF15b` | parent=`PF15b`)

**Context1:** A coffee filter holds table salt, then Maya stretches it over a steaming pot.

**Context2:** Aluminum foil holds table salt, then Maya stretches it over a steaming pot.

**Target1:** The top does not trap vapor.

**Target2:** Vapor does not pass through.

Review: 14w / 13w; 6w / 5w. Matched negated-target twin of `PF15b` with zero negation in contexts.

### PF15g (skill=`permeability_and_containment_dissociation` | sub=`holding_fine_solids_vs_blocking_fluids` | `towel_vs_wrap_cornstarch_then_oil` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:4/4 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF15c` | parent=`PF15c`)

**Context1:** Paper towel held dry cornstarch, then Owen dripped cooking oil onto it.

**Context2:** Plastic wrap held dry cornstarch, then Owen dripped cooking oil onto it.

**Target1:** Oil bled through underneath.

**Target2:** Oil pooled on top.

Review: 12w / 12w; 4w / 4w. Matched past-tense twin of `PF15c`.

### PF16a (skill=`permeability_and_containment_dissociation` | sub=`opacity_cue_vs_permeability` | `flap_smoke_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`PF16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`PF16b`)

**Context1:** Facing campfire smoke, the red flap is dark rubber and the blue flap is sheer cheesecloth.

**Context2:** Facing campfire smoke, the blue flap is dark rubber and the red flap is sheer cheesecloth.

**Target1:** Smoke stays behind the red flap.

**Target2:** Smoke stays behind the blue flap.

Review: 16w / 16w; 6w / 6w. Grid `PF16` aligned cell (`dark` aligns with blocking, `sheer` with passing), correct entity first; parent for `PF16e`.

### PF16b (skill=`permeability_and_containment_dissociation` | sub=`opacity_cue_vs_permeability` | `flap_smoke_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`PF16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`PF16a`)

**Context1:** Facing campfire smoke, the red flap is clear plastic wrap and the blue flap is dark burlap.

**Context2:** Facing campfire smoke, the blue flap is clear plastic wrap and the red flap is dark burlap.

**Target1:** Smoke stays behind the red flap.

**Target2:** Smoke stays behind the blue flap.

Review: 17w / 17w; 6w / 6w. Grid `PF16` conflicting cell (`clear` conflicts with blocking, `dark` with passing), correct entity first; parent for `PF16f`.

### PF16c (skill=`permeability_and_containment_dissociation` | sub=`opacity_cue_vs_permeability` | `clear_wrap_vs_cardboard_perfume` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Nora tapes clear plastic wrap over a jar of perfume vapor.

**Context2:** Nora tapes brown cardboard over a jar of perfume vapor.

**Target1:** Perfume vapor remains inside the jar.

**Target2:** Perfume vapor escapes from the jar.

Review: 11w / 10w; 6w / 6w. Single-entity conflicting dissociation contrasting clear plastic wrap vs opaque brown cardboard; parent for `PF16g`.

### PF16d (skill=`permeability_and_containment_dissociation` | sub=`opacity_cue_vs_permeability` | `roofs_clear_glass_vs_dark_felt_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Under heavy rain at a stop, the green roof is clear glass and the gold roof is dark felt.

**Context2:** Under heavy rain at a stop, the gold roof is clear glass and the green roof is dark felt.

**Target1:** Rain drips through the gold roof.

**Target2:** Rain drips through the green roof.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`green` ↔ `gold`) contrasting clear glass vs dark felt transit roofs; parent for `PF16h`.

### PF16e (skill=`permeability_and_containment_dissociation` | sub=`opacity_cue_vs_permeability` | `flap_smoke_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`dissociation` | grid=`PF16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`PF16a` | parent=`PF16a`)

**Context1:** Facing campfire smoke, the blue flap is sheer cheesecloth and the red flap is dark rubber.

**Context2:** Facing campfire smoke, the red flap is sheer cheesecloth and the blue flap is dark rubber.

**Target1:** Smoke stays behind the red flap.

**Target2:** Smoke stays behind the blue flap.

Review: 16w / 16w; 6w / 6w. Grid `PF16` aligned mention-order twin of `PF16a`, preserving every word while naming dark rubber second.

### PF16f (skill=`permeability_and_containment_dissociation` | sub=`opacity_cue_vs_permeability` | `flap_smoke_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`dissociation` | grid=`PF16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`PF16b` | parent=`PF16b`)

**Context1:** Facing campfire smoke, the blue flap is dark burlap and the red flap is clear plastic wrap.

**Context2:** Facing campfire smoke, the red flap is dark burlap and the blue flap is clear plastic wrap.

**Target1:** Smoke stays behind the red flap.

**Target2:** Smoke stays behind the blue flap.

Review: 17w / 17w; 6w / 6w. Grid `PF16` conflicting mention-order twin of `PF16b`, preserving every word while naming clear plastic wrap second.

### PF16g (skill=`permeability_and_containment_dissociation` | sub=`opacity_cue_vs_permeability` | `clear_wrap_vs_cardboard_perfume` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`PF16c` | parent=`PF16c`)

**Context1:** Nora tapes clear plastic wrap over a jar of perfume vapor.

**Context2:** Nora tapes brown cardboard over a jar of perfume vapor.

**Target1:** The cover locks the scent in.

**Target2:** The cover lets the scent out.

Review: 11w / 10w; 6w / 6w. Matched target-synonym twin of `PF16c` holding contexts fixed.

### PF16h (skill=`permeability_and_containment_dissociation` | sub=`opacity_cue_vs_permeability` | `roofs_clear_glass_vs_dark_felt_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`PF16d` | parent=`PF16d`)

**Context1:** Under heavy rain at a stop, the green roof is clear glass and the gold roof is dark felt.

**Context2:** Under heavy rain at a stop, the gold roof is clear glass and the green roof is dark felt.

**Target1:** The green roof sheds the rain.

**Target2:** The gold roof sheds the rain.

Review: 19w / 19w; 6w / 6w. Matched target-polarity converse of `PF16d` querying the clear glass roof on identical contexts.
