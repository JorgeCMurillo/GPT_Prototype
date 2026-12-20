# Material dynamics: mixing_dissolving_and_settling

Compiled release `material_dynamics_v0_1` containing **150 pairs** across **1 family**, **4 skills**, **16 sub-scenarios**, and **96 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `mixing_dissolving_and_settling` | `solubility_in_water` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `mixing_dissolving_and_settling` | `dissolution_rate_factors` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `mixing_dissolving_and_settling` | `liquid_miscibility_and_suspension_settling` | 4 | 24 | 37 (24 + 13) | 25.00% |
| `mixing_dissolving_and_settling` | `mixing_and_settling_dissociation` | 4 | 24 | 39 (24 + 15) | 25.00% |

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
