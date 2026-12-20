# Material dynamics: drying_curing_and_environmental_aging

Compiled release `material_dynamics_v0_1` containing **166 pairs** across **1 family**, **4 skills**, **16 sub-scenarios**, and **112 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `drying_curing_and_environmental_aging` | `drying_curing_and_hardening` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `drying_curing_and_environmental_aging` | `rusting_and_moisture_corrosion` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `drying_curing_and_environmental_aging` | `moisture_swelling_warping_and_uv_aging` | 4 | 32 | 45 (32 + 13) | 25.00% |
| `drying_curing_and_environmental_aging` | `aging_and_curing_dissociation` | 4 | 32 | 47 (32 + 15) | 25.00% |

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
