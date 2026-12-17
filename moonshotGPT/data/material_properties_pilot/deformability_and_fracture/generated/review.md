# Material properties: deformability_and_fracture

Compiled release `material_properties_v0_1` containing **118 pairs** across **1 family**, **4 skills**, **16 sub-scenarios**, and **64 scenes**.

Context1 supports Target1; Context2 supports Target2.

## Family & skill weighting

Equal family weight -> equal skills within family -> equal sub-scenarios within skill -> equal scenes within sub-scenario -> equal contrast designs within scene -> equal paired variants within design.

| Family | Skill | Sub-scenarios | Scenes | Pairs (core + ctrl) | Share of score |
| --- | --- | ---: | ---: | ---: | ---: |
| `deformability_and_fracture` | `rigidity_flexibility_and_plastic_molding` | 4 | 16 | 29 (16 + 13) | 25.00% |
| `deformability_and_fracture` | `brittle_fracture_vs_tough_impact` | 4 | 16 | 29 (16 + 13) | 25.00% |
| `deformability_and_fracture` | `tear_and_pull_resistance_and_wet_weakening` | 4 | 16 | 29 (16 + 13) | 25.00% |
| `deformability_and_fracture` | `deformability_and_fracture_dissociation` | 4 | 16 | 31 (16 + 15) | 25.00% |

## Family: `deformability_and_fracture` (64 scenes, 118 pairs)

### DF01a (skill=`rigidity_flexibility_and_plastic_molding` | sub=`draping_and_conforming_over_edges` | `cotton_cloth_vs_oak_wood_edge` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Hugo lays a strip of cotton cloth halfway off a table edge.

**Context2:** Hugo lays a strip of oak wood halfway off a table edge.

**Target1:** The free end droops down.

**Target2:** The free end stays straight.

Review: 12w / 12w; 5w / 5w. Household overhang baseline contrasting flexible cotton cloth vs rigid oak wood; parent for passive `DF01f`.

### DF01b (skill=`rigidity_flexibility_and_plastic_molding` | sub=`draping_and_conforming_over_edges` | `silicone_vs_slate_round_pipe` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Priya sets a square of silicone across a round pipe.

**Context2:** Priya sets a square of slate across a round pipe.

**Target1:** The square drapes around the pipe.

**Target2:** The square balances stiffly on top.

Review: 10w / 10w; 6w / 6w. Workshop curve-draping baseline contrasting flexible silicone vs rigid slate; parent for `DF01g`.

### DF01c (skill=`rigidity_flexibility_and_plastic_molding` | sub=`draping_and_conforming_over_edges` | `vinyl_tarp_vs_glass_curved_rail` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Jude sets a band of vinyl tarp over a curved rail.

**Context2:** Jude sets a band of glass over a curved rail.

**Target1:** The band conforms to the curve.

**Target2:** The band keeps a stiff line.

Review: 11w / 10w; 6w / 6w. Outdoor rail baseline contrasting flexible vinyl tarp vs rigid glass.

### DF01d (skill=`rigidity_flexibility_and_plastic_molding` | sub=`draping_and_conforming_over_edges` | `swatches_felt_vs_slate_rail_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Laid over a fence rail, the red swatch is felt and the blue swatch is slate.

**Context2:** Laid over a fence rail, the blue swatch is felt and the red swatch is slate.

**Target1:** The red swatch hangs downward.

**Target2:** The blue swatch hangs downward.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) contrasting draping felt vs rigid slate swatches; parent for `DF01e`.

### DF01e (skill=`rigidity_flexibility_and_plastic_molding` | sub=`draping_and_conforming_over_edges` | `swatches_felt_vs_slate_rail_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF01d` | parent=`DF01d`)

**Context1:** Laid over a fence rail, the blue swatch is slate and the red swatch is felt.

**Context2:** Laid over a fence rail, the red swatch is slate and the blue swatch is felt.

**Target1:** The red swatch hangs downward.

**Target2:** The blue swatch hangs downward.

Review: 16w / 16w; 5w / 5w. Strict mention-order twin of `DF01d`, preserving every word while naming rigid slate first.

### DF01f (skill=`rigidity_flexibility_and_plastic_molding` | sub=`draping_and_conforming_over_edges` | `cotton_cloth_vs_oak_wood_edge` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:5/5 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF01a` | parent=`DF01a`)

**Context1:** A strip of cotton cloth is laid halfway off a table edge by Hugo.

**Context2:** A strip of oak wood is laid halfway off a table edge by Hugo.

**Target1:** The free end droops down.

**Target2:** The free end stays straight.

Review: 14w / 14w; 5w / 5w. Matched passive-voice twin of `DF01a` holding targets fixed.

### DF01g (skill=`rigidity_flexibility_and_plastic_molding` | sub=`draping_and_conforming_over_edges` | `silicone_vs_slate_round_pipe` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF01b` | parent=`DF01b`)

**Context1:** Priya sets a square of silicone across a round pipe.

**Context2:** Priya sets a square of slate across a round pipe.

**Target1:** The square hugs the curved pipe.

**Target2:** The square rests straight on top.

Review: 10w / 10w; 6w / 6w. Matched target-synonym twin of `DF01b` holding contexts fixed.

### DF02a (skill=`rigidity_flexibility_and_plastic_molding` | sub=`folding_and_rolling_sheets` | `thick_leather_vs_steel_coil` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mina tries to roll a thick strip of leather into a coil by hand.

**Context2:** Mina tries to roll a thick strip of steel into a coil by hand.

**Target1:** The strip coils into a roll.

**Target2:** The strip stays stiffly straight.

Review: 14w / 14w; 6w / 5w. Thickness-matched rolling baseline contrasting flexible leather vs rigid steel; parent for `DF02e`.

### DF02b (skill=`rigidity_flexibility_and_plastic_molding` | sub=`folding_and_rolling_sheets` | `thick_canvas_vs_oak_wood_fold` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Omar presses both ends of a thick rectangle of canvas together by hand.

**Context2:** Omar presses both ends of a thick rectangle of oak wood together by hand.

**Target1:** The rectangle folds in half.

**Target2:** The rectangle remains unbent.

Review: 13w / 14w; 5w / 4w. Thickness-matched folding baseline contrasting woven canvas vs oak wood with zero context negation; parent for `DF02f`.

### DF02c (skill=`rigidity_flexibility_and_plastic_molding` | sub=`folding_and_rolling_sheets` | `paper_vs_ceramic_backpack_curl` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ines pushes the ends of a sheet of paper inward to fit a backpack.

**Context2:** Ines pushes the ends of a sheet of ceramic inward to fit a backpack.

**Target1:** The sheet bends into a curve.

**Target2:** The sheet resists curving inward.

Review: 14w / 14w; 6w / 5w. Transit packing baseline contrasting flexible paper vs rigid ceramic.

### DF02d (skill=`rigidity_flexibility_and_plastic_molding` | sub=`folding_and_rolling_sheets` | `straps_rubber_vs_iron_loop_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Pulled end to end by hand, the tan strap is thick rubber and the gray strap is thick iron.

**Context2:** Pulled end to end by hand, the gray strap is thick rubber and the tan strap is thick iron.

**Target1:** The tan strap loops around easily.

**Target2:** The gray strap loops around easily.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting thickness-matched rubber vs iron straps; parent for `DF02g`.

### DF02e (skill=`rigidity_flexibility_and_plastic_molding` | sub=`folding_and_rolling_sheets` | `thick_leather_vs_steel_coil` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:14/14, T:6/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF02a` | parent=`DF02a`)

**Context1:** Mina works to curl a thick strip of leather into a roll by hand.

**Context2:** Mina works to curl a thick strip of steel into a roll by hand.

**Target1:** The strip coils into a roll.

**Target2:** The strip stays stiffly straight.

Review: 14w / 14w; 6w / 5w. Matched synonym-predicate twin of `DF02a` holding targets fixed.

### DF02f (skill=`rigidity_flexibility_and_plastic_molding` | sub=`folding_and_rolling_sheets` | `thick_canvas_vs_oak_wood_fold` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:6/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF02b` | parent=`DF02b`)

**Context1:** Omar presses both ends of a thick rectangle of canvas together by hand.

**Context2:** Omar presses both ends of a thick rectangle of oak wood together by hand.

**Target1:** The rectangle does not stay rigid.

**Target2:** The rectangle does not fold over.

Review: 13w / 14w; 6w / 6w. Matched negated-target twin of `DF02b` with zero negation in contexts.

### DF02g (skill=`rigidity_flexibility_and_plastic_molding` | sub=`folding_and_rolling_sheets` | `straps_rubber_vs_iron_loop_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF02d` | parent=`DF02d`)

**Context1:** Pulled end to end by hand, the tan strap is thick rubber and the gray strap is thick iron.

**Context2:** Pulled end to end by hand, the gray strap is thick rubber and the tan strap is thick iron.

**Target1:** The gray strap keeps a straight line.

**Target2:** The tan strap keeps a straight line.

Review: 19w / 19w; 7w / 7w. Matched target-polarity converse of `DF02d` querying the thick iron strap on identical contexts.

### DF03a (skill=`rigidity_flexibility_and_plastic_molding` | sub=`plastic_molding_and_holding_shape` | `modeling_clay_vs_brick_palms` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Caleb rolls a lump of modeling clay between both palms.

**Context2:** Caleb rolls a lump of brick between both palms.

**Target1:** The lump stretches into a rope.

**Target2:** The lump keeps its blocky form.

Review: 10w / 9w; 6w / 6w. Permanent plastic shaping baseline contrasting modeling clay vs rigid brick; parent for `DF03e`.

### DF03b (skill=`rigidity_flexibility_and_plastic_molding` | sub=`plastic_molding_and_holding_shape` | `putty_vs_granite_pinch` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:6/7 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Zoe pinches a chunk of putty between her fingers.

**Context2:** Zoe pinches a chunk of granite between her fingers.

**Target1:** The chunk molds to her grip.

**Target2:** The chunk stays firm in her grip.

Review: 9w / 9w; 6w / 7w. Workshop molding baseline contrasting soft putty vs rigid granite with zero context negation; parent for `DF03f`.

### DF03c (skill=`rigidity_flexibility_and_plastic_molding` | sub=`plastic_molding_and_holding_shape` | `cold_butter_vs_ceramic_spoon` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:7/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Rita presses a spoon firmly into a block of cold butter.

**Context2:** Rita presses a spoon firmly into a block of ceramic.

**Target1:** The block yields and takes a hollow.

**Target2:** The block holds its original outline.

Review: 11w / 10w; 7w / 6w. Kitchen plastic-yielding contrast between cold butter vs rigid ceramic; parent for past-tense `DF03g`.

### DF03d (skill=`rigidity_flexibility_and_plastic_molding` | sub=`plastic_molding_and_holding_shape` | `chunks_wax_vs_concrete_curb_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Squeezed firmly by hand on a curb, the left chunk is soft wax and the right chunk is concrete.

**Context2:** Squeezed firmly by hand on a curb, the right chunk is soft wax and the left chunk is concrete.

**Target1:** The left chunk reshapes permanently.

**Target2:** The right chunk reshapes permanently.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting soft wax vs concrete chunks; parent for `DF03h`.

### DF03e (skill=`rigidity_flexibility_and_plastic_molding` | sub=`plastic_molding_and_holding_shape` | `modeling_clay_vs_brick_palms` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF03a` | parent=`DF03a`)

**Context1:** Caleb rubs a lump of modeling clay between his hands.

**Context2:** Caleb rubs a lump of brick between his hands.

**Target1:** The lump stretches into a rope.

**Target2:** The lump keeps its blocky form.

Review: 10w / 9w; 6w / 6w. Matched synonym-predicate twin of `DF03a` holding targets fixed.

### DF03f (skill=`rigidity_flexibility_and_plastic_molding` | sub=`plastic_molding_and_holding_shape` | `putty_vs_granite_pinch` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:8/7 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF03b` | parent=`DF03b`)

**Context1:** Zoe pinches a chunk of putty between her fingers.

**Context2:** Zoe pinches a chunk of granite between her fingers.

**Target1:** The chunk does not keep its old shape.

**Target2:** The chunk does not yield to fingers.

Review: 9w / 9w; 8w / 7w. Matched negated-target twin of `DF03b` with zero negation in contexts.

### DF03g (skill=`rigidity_flexibility_and_plastic_molding` | sub=`plastic_molding_and_holding_shape` | `cold_butter_vs_ceramic_spoon` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:7/6 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF03c` | parent=`DF03c`)

**Context1:** Rita pressed a spoon firmly into a block of cold butter.

**Context2:** Rita pressed a spoon firmly into a block of ceramic.

**Target1:** The block yielded and took a hollow.

**Target2:** The block held its original outline.

Review: 11w / 10w; 7w / 6w. Matched past-tense twin of `DF03c`.

### DF03h (skill=`rigidity_flexibility_and_plastic_molding` | sub=`plastic_molding_and_holding_shape` | `chunks_wax_vs_concrete_curb_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF03d` | parent=`DF03d`)

**Context1:** Squeezed firmly by hand on a curb, the left chunk is soft wax and the right chunk is concrete.

**Context2:** Squeezed firmly by hand on a curb, the right chunk is soft wax and the left chunk is concrete.

**Target1:** The right chunk remains unchanged.

**Target2:** The left chunk remains unchanged.

Review: 19w / 19w; 5w / 5w. Matched target-polarity converse of `DF03d` querying the concrete chunk on identical contexts.

### DF04a (skill=`rigidity_flexibility_and_plastic_molding` | sub=`reverse_rigid_vs_flexible_or_malleable` | `strip_overhang_cotton_vs_oak_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:6/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Set halfway past a table edge, a strip droops down toward the floor.

**Context2:** Set halfway past a table edge, a strip sticks straight out into the air.

**Target1:** The strip consists of cotton cloth.

**Target2:** The strip consists of oak wood.

Review: 13w / 14w; 6w / 6w. Reverse material diagnosis from overhanging strip draping vs staying straight; parent for `DF04f`.

### DF04b (skill=`rigidity_flexibility_and_plastic_molding` | sub=`reverse_rigid_vs_flexible_or_malleable` | `lump_palms_clay_vs_granite_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/4 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Squeezed between both palms, a lump reshapes smoothly and keeps the new curve.

**Context2:** Squeezed between both palms, a lump stays hard and keeps its blocky form.

**Target1:** The lump is modeling clay.

**Target2:** The lump is granite.

Review: 13w / 13w; 5w / 4w. Reverse material diagnosis from permanent plastic reshaping vs rigid resistance; parent for past-tense `DF04g`.

### DF04c (skill=`rigidity_flexibility_and_plastic_molding` | sub=`reverse_rigid_vs_flexible_or_malleable` | `piece_thumbs_moldable_vs_rigid_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/12, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Pressed between two thumbs, a piece bends smoothly and holds the new crease.

**Context2:** Pressed between two thumbs, a piece resists pressure and stays completely straight.

**Target1:** The piece is moldable.

**Target2:** The piece is rigid.

Review: 13w / 12w; 4w / 4w. Anonymous-substance reverse diagnostic on permanent creasing vs rigid resistance.

### DF04d (skill=`rigidity_flexibility_and_plastic_molding` | sub=`reverse_rigid_vs_flexible_or_malleable` | `bands_post_drape_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Laid over a post, the brown band drapes down the sides while the gray band juts straight out.

**Context2:** Laid over a post, the gray band drapes down the sides while the brown band juts straight out.

**Target1:** The brown band bends easily.

**Target2:** The gray band bends easily.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `DF04e`.

### DF04e (skill=`rigidity_flexibility_and_plastic_molding` | sub=`reverse_rigid_vs_flexible_or_malleable` | `bands_post_drape_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`anonymous_substance` | matched=`DF04d` | parent=`DF04d`)

**Context1:** Laid over a post, the gray band juts straight out while the brown band drapes down the sides.

**Context2:** Laid over a post, the brown band juts straight out while the gray band drapes down the sides.

**Target1:** The brown band bends easily.

**Target2:** The gray band bends easily.

Review: 18w / 18w; 5w / 5w. Strict mention-order twin of `DF04d`, preserving every word while naming the rigid band first.

### DF04f (skill=`rigidity_flexibility_and_plastic_molding` | sub=`reverse_rigid_vs_flexible_or_malleable` | `strip_overhang_cotton_vs_oak_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:5/5 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF04a` | parent=`DF04a`)

**Context1:** Set halfway past a table edge, a strip droops down toward the floor.

**Context2:** Set halfway past a table edge, a strip sticks straight out into the air.

**Target1:** Cotton cloth forms the strip.

**Target2:** Oak wood forms the strip.

Review: 13w / 14w; 5w / 5w. Matched target-synonym twin of `DF04a` holding contexts fixed.

### DF04g (skill=`rigidity_flexibility_and_plastic_molding` | sub=`reverse_rigid_vs_flexible_or_malleable` | `lump_palms_clay_vs_granite_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/4 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF04b` | parent=`DF04b`)

**Context1:** Squeezed between both palms, a lump reshaped smoothly and kept the new curve.

**Context2:** Squeezed between both palms, a lump stayed hard and kept its blocky form.

**Target1:** The lump was modeling clay.

**Target2:** The lump was granite.

Review: 13w / 13w; 5w / 4w. Matched past-tense twin of `DF04b`.

### DF05a (skill=`brittle_fracture_vs_tough_impact` | sub=`dropped_on_hard_ground` | `ceramic_vs_steel_mug_concrete` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Nadia drops a ceramic mug off a counter onto concrete.

**Context2:** Nadia drops a steel mug off a counter onto concrete.

**Target1:** The mug shatters into pieces.

**Target2:** The mug stays in one piece.

Review: 10w / 10w; 5w / 6w. Household drop baseline contrasting brittle ceramic vs tough steel mug; parent for passive `DF05f`.

### DF05b (skill=`brittle_fracture_vs_tough_impact` | sub=`dropped_on_hard_ground` | `glass_vs_hard_plastic_plate_pavement` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Devon lets a glass plate fall from waist height onto pavement.

**Context2:** Devon lets a hard plastic plate fall from waist height onto pavement.

**Target1:** The plate breaks apart on impact.

**Target2:** The plate remains whole on impact.

Review: 11w / 12w; 6w / 6w. Pavement drop baseline contrasting brittle glass vs tough hard plastic; parent for `DF05g`.

### DF05c (skill=`brittle_fracture_vs_tough_impact` | sub=`dropped_on_hard_ground` | `unglazed_clay_vs_aluminum_planter` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** A gust knocks an unglazed clay planter off a stone ledge.

**Context2:** A gust knocks an aluminum planter off a stone ledge.

**Target1:** The planter splits into jagged chunks.

**Target2:** The planter holds together intact.

Review: 11w / 10w; 6w / 5w. Outdoor drop contrast between brittle unglazed clay vs tough aluminum planter.

### DF05d (skill=`brittle_fracture_vs_tough_impact` | sub=`dropped_on_hard_ground` | `discs_hard_candy_vs_rubber_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Tossed onto concrete, the red disc is hard candy and the blue disc is rubber.

**Context2:** Tossed onto concrete, the blue disc is hard candy and the red disc is rubber.

**Target1:** The red disc cracks apart.

**Target2:** The blue disc cracks apart.

Review: 15w / 15w; 5w / 5w. Exact word-bag swap (`red` ↔ `blue`) contrasting brittle hard candy vs tough rubber discs; parent for `DF05e`.

### DF05e (skill=`brittle_fracture_vs_tough_impact` | sub=`dropped_on_hard_ground` | `discs_hard_candy_vs_rubber_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:15/15, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF05d` | parent=`DF05d`)

**Context1:** Tossed onto concrete, the blue disc is rubber and the red disc is hard candy.

**Context2:** Tossed onto concrete, the red disc is rubber and the blue disc is hard candy.

**Target1:** The red disc cracks apart.

**Target2:** The blue disc cracks apart.

Review: 15w / 15w; 5w / 5w. Strict mention-order twin of `DF05d`, preserving every word while naming rubber first.

### DF05f (skill=`brittle_fracture_vs_tough_impact` | sub=`dropped_on_hard_ground` | `ceramic_vs_steel_mug_concrete` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:5/6 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DF05a` | parent=`DF05a`)

**Context1:** A ceramic mug is dropped off a counter onto concrete by Nadia.

**Context2:** A steel mug is dropped off a counter onto concrete by Nadia.

**Target1:** The mug shatters into pieces.

**Target2:** The mug stays in one piece.

Review: 12w / 12w; 5w / 6w. Matched passive-voice twin of `DF05a` holding targets fixed.

### DF05g (skill=`brittle_fracture_vs_tough_impact` | sub=`dropped_on_hard_ground` | `glass_vs_hard_plastic_plate_pavement` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`street_transit` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DF05b` | parent=`DF05b`)

**Context1:** Devon lets a glass plate fall from waist height onto pavement.

**Context2:** Devon lets a hard plastic plate fall from waist height onto pavement.

**Target1:** The plate fractures into shards.

**Target2:** The plate survives in one piece.

Review: 11w / 12w; 5w / 6w. Matched target-synonym twin of `DF05b` holding contexts fixed.

### DF06a (skill=`brittle_fracture_vs_tough_impact` | sub=`snapping_under_bending` | `dry_pasta_vs_rubber_stick_bend` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/6 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Priya bends a stick of dry pasta sharply with both hands.

**Context2:** Priya bends a stick of rubber sharply with both hands.

**Target1:** The stick snaps into halves.

**Target2:** The stick curves in one piece.

Review: 11w / 10w; 5w / 6w. Kitchen bending-fracture baseline contrasting brittle dry pasta vs flexible rubber; parent for `DF06e`.

### DF06b (skill=`brittle_fracture_vs_tough_impact` | sub=`snapping_under_bending` | `chalk_vs_copper_thin_rod_bend` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Jude bends a thin rod of chalk sharply at the middle.

**Context2:** Jude bends a thin rod of copper sharply at the middle.

**Target1:** The rod breaks in two.

**Target2:** The rod bends intact.

Review: 11w / 11w; 5w / 4w. Workshop bending contrast between brittle chalk vs ductile copper with zero context negation; parent for `DF06f`.

### DF06c (skill=`brittle_fracture_vs_tough_impact` | sub=`snapping_under_bending` | `charcoal_vs_silicone_stick_twist` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:4/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ines twists a slender stick of charcoal sharply between her thumbs.

**Context2:** Ines twists a slender stick of silicone sharply between her thumbs.

**Target1:** The stick fractures apart.

**Target2:** The stick yields in one piece.

Review: 11w / 11w; 4w / 6w. Outdoor camp contrast between brittle charcoal vs flexible silicone stick.

### DF06d (skill=`brittle_fracture_vs_tough_impact` | sub=`snapping_under_bending` | `sticks_hard_candy_vs_leather_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`binding_control` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Bent sharply by hand, the tan stick is hard candy and the gray stick is leather.

**Context2:** Bent sharply by hand, the gray stick is hard candy and the tan stick is leather.

**Target1:** The tan stick splits in two.

**Target2:** The gray stick splits in two.

Review: 16w / 16w; 6w / 6w. Exact word-bag swap (`tan` ↔ `gray`) contrasting brittle hard candy vs flexible leather sticks; parent for `DF06g`.

### DF06e (skill=`brittle_fracture_vs_tough_impact` | sub=`snapping_under_bending` | `dry_pasta_vs_rubber_stick_bend` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:5/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF06a` | parent=`DF06a`)

**Context1:** Priya flexes a stick of dry pasta hard between both hands.

**Context2:** Priya flexes a stick of rubber hard between both hands.

**Target1:** The stick snaps into halves.

**Target2:** The stick curves in one piece.

Review: 11w / 10w; 5w / 6w. Matched synonym-predicate twin of `DF06a` holding targets fixed.

### DF06f (skill=`brittle_fracture_vs_tough_impact` | sub=`snapping_under_bending` | `chalk_vs_copper_thin_rod_bend` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DF06b` | parent=`DF06b`)

**Context1:** Jude bends a thin rod of chalk sharply at the middle.

**Context2:** Jude bends a thin rod of copper sharply at the middle.

**Target1:** The rod does not stay joined.

**Target2:** The rod does not break apart.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `DF06b` with zero negation in contexts.

### DF06g (skill=`brittle_fracture_vs_tough_impact` | sub=`snapping_under_bending` | `sticks_hard_candy_vs_leather_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF06d` | parent=`DF06d`)

**Context1:** Bent sharply by hand, the tan stick is hard candy and the gray stick is leather.

**Context2:** Bent sharply by hand, the gray stick is hard candy and the tan stick is leather.

**Target1:** The gray stick stays joined together.

**Target2:** The tan stick stays joined together.

Review: 16w / 16w; 6w / 6w. Matched target-polarity converse of `DF06d` querying the leather stick on identical contexts.

### DF07a (skill=`brittle_fracture_vs_tough_impact` | sub=`crushing_and_hammer_strikes` | `thick_plaster_vs_oak_tile_hammer` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mina strikes a thick dry plaster tile with a hammer.

**Context2:** Mina strikes a thick oak wood tile with a hammer.

**Target1:** The tile cracks into fragments.

**Target2:** The tile stays whole.

Review: 10w / 10w; 5w / 4w. Thickness-matched hammer baseline contrasting brittle dry plaster vs tough oak wood; parent for `DF07e`.

### DF07b (skill=`brittle_fracture_vs_tough_impact` | sub=`crushing_and_hammer_strikes` | `eggshell_vs_rubber_dictionary` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/4 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Omar sets a heavy dictionary down onto a scrap of eggshell.

**Context2:** Omar sets a heavy dictionary down onto a scrap of rubber.

**Target1:** The scrap crushes into shards.

**Target2:** The scrap survives intact.

Review: 11w / 11w; 5w / 4w. Crushing baseline contrasting fragile eggshell vs tough rubber with zero context negation; parent for `DF07f`.

### DF07c (skill=`brittle_fracture_vs_tough_impact` | sub=`crushing_and_hammer_strikes` | `thick_slate_vs_brass_slab_mallet` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Caleb hits a thick slate slab hard with a mallet.

**Context2:** Caleb hits a thick brass slab hard with a mallet.

**Target1:** The slab splits into chunks.

**Target2:** The slab holds its whole form.

Review: 10w / 10w; 5w / 6w. Thickness-matched mallet contrast between brittle slate vs tough brass; parent for past-tense `DF07g`.

### DF07d (skill=`brittle_fracture_vs_tough_impact` | sub=`crushing_and_hammer_strikes` | `blocks_charcoal_vs_aluminum_mallet_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Whacked with a mallet on a stump, the left block is charcoal and the right block is aluminum.

**Context2:** Whacked with a mallet on a stump, the right block is charcoal and the left block is aluminum.

**Target1:** The left block crumbles apart.

**Target2:** The right block crumbles apart.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting brittle charcoal vs tough aluminum blocks; parent for `DF07h`.

### DF07e (skill=`brittle_fracture_vs_tough_impact` | sub=`crushing_and_hammer_strikes` | `thick_plaster_vs_oak_tile_hammer` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF07a` | parent=`DF07a`)

**Context1:** Mina hits a thick dry plaster tile using a hammer.

**Context2:** Mina hits a thick oak wood tile using a hammer.

**Target1:** The tile cracks into fragments.

**Target2:** The tile stays whole.

Review: 10w / 10w; 5w / 4w. Matched synonym-predicate twin of `DF07a` holding targets fixed.

### DF07f (skill=`brittle_fracture_vs_tough_impact` | sub=`crushing_and_hammer_strikes` | `eggshell_vs_rubber_dictionary` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | control=`target_form` | target_form=`negated` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF07b` | parent=`DF07b`)

**Context1:** Omar sets a heavy dictionary down onto a scrap of eggshell.

**Context2:** Omar sets a heavy dictionary down onto a scrap of rubber.

**Target1:** The scrap does not stay whole.

**Target2:** The scrap does not break apart.

Review: 11w / 11w; 6w / 6w. Matched negated-target twin of `DF07b` with zero negation in contexts.

### DF07g (skill=`brittle_fracture_vs_tough_impact` | sub=`crushing_and_hammer_strikes` | `thick_slate_vs_brass_slab_mallet` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:5/6 | control=`tense` | tense=`past` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DF07c` | parent=`DF07c`)

**Context1:** Caleb hit a thick slate slab hard with a mallet.

**Context2:** Caleb hit a thick brass slab hard with a mallet.

**Target1:** The slab split into chunks.

**Target2:** The slab held its whole form.

Review: 10w / 10w; 5w / 6w. Matched past-tense twin of `DF07c`.

### DF07h (skill=`brittle_fracture_vs_tough_impact` | sub=`crushing_and_hammer_strikes` | `blocks_charcoal_vs_aluminum_mallet_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF07d` | parent=`DF07d`)

**Context1:** Whacked with a mallet on a stump, the left block is charcoal and the right block is aluminum.

**Context2:** Whacked with a mallet on a stump, the right block is charcoal and the left block is aluminum.

**Target1:** The right block remains intact.

**Target2:** The left block remains intact.

Review: 18w / 18w; 5w / 5w. Matched target-polarity converse of `DF07d` querying the aluminum block on identical contexts.

### DF08a (skill=`brittle_fracture_vs_tough_impact` | sub=`reverse_brittle_vs_tough_diagnosis` | `mug_drop_ceramic_vs_steel_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Knocked onto concrete from a shelf, a mug shatters into jagged shards.

**Context2:** Knocked onto concrete from a shelf, a mug clatters and stays whole.

**Target1:** The mug consists of ceramic.

**Target2:** The mug consists of steel.

Review: 12w / 12w; 5w / 5w. Reverse material diagnosis from concrete drop shattering vs surviving; parent for `DF08f`.

### DF08b (skill=`brittle_fracture_vs_tough_impact` | sub=`reverse_brittle_vs_tough_diagnosis` | `dome_step_eggshell_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:4/5 | tier=`simple_baseline` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Stepped on along a path, a hollow dome crushes into sharp flakes.

**Context2:** Stepped on along a path, a hollow dome holds up without cracking.

**Target1:** The dome is eggshell.

**Target2:** The dome is hard plastic.

Review: 12w / 12w; 4w / 5w. Reverse material diagnosis from footstep crushing vs holding up; parent for past-tense `DF08g`.

### DF08c (skill=`brittle_fracture_vs_tough_impact` | sub=`reverse_brittle_vs_tough_diagnosis` | `rod_bend_brittle_vs_tough_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/14, T:4/4 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`anonymous_substance`)

**Context1:** Bent sharply at the middle by hand, a rod snaps into two halves.

**Context2:** Bent sharply at the middle by hand, a rod curves deeply and stays joined.

**Target1:** The rod is brittle.

**Target2:** The rod is tough.

Review: 13w / 14w; 4w / 4w. Anonymous-substance reverse diagnostic on brittle snapping vs tough bending.

### DF08d (skill=`brittle_fracture_vs_tough_impact` | sub=`reverse_brittle_vs_tough_diagnosis` | `tiles_wrench_fracture_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`anonymous_substance`)

**Context1:** Hit with a wrench, the brown tile shatters into shards while the gray tile stays whole.

**Context2:** Hit with a wrench, the gray tile shatters into shards while the brown tile stays whole.

**Target1:** The brown tile fractures easily.

**Target2:** The gray tile fractures easily.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`brown` ↔ `gray`) anonymous reverse diagnostic; parent for `DF08e`.

### DF08e (skill=`brittle_fracture_vs_tough_impact` | sub=`reverse_brittle_vs_tough_diagnosis` | `tiles_wrench_fracture_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`workshop_shipping` | matter_class=`rigid_solid` | material_evidence=`anonymous_substance` | matched=`DF08d` | parent=`DF08d`)

**Context1:** Hit with a wrench, the gray tile stays whole while the brown tile shatters into shards.

**Context2:** Hit with a wrench, the brown tile stays whole while the gray tile shatters into shards.

**Target1:** The brown tile fractures easily.

**Target2:** The gray tile fractures easily.

Review: 16w / 16w; 5w / 5w. Strict mention-order twin of `DF08d`, preserving every word while naming the surviving tile first.

### DF08f (skill=`brittle_fracture_vs_tough_impact` | sub=`reverse_brittle_vs_tough_diagnosis` | `mug_drop_ceramic_vs_steel_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:4/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DF08a` | parent=`DF08a`)

**Context1:** Knocked onto concrete from a shelf, a mug shatters into jagged shards.

**Context2:** Knocked onto concrete from a shelf, a mug clatters and stays whole.

**Target1:** Ceramic forms the mug.

**Target2:** Steel forms the mug.

Review: 12w / 12w; 4w / 4w. Matched target-synonym twin of `DF08a` holding contexts fixed.

### DF08g (skill=`brittle_fracture_vs_tough_impact` | sub=`reverse_brittle_vs_tough_diagnosis` | `dome_step_eggshell_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:12/12, T:4/5 | control=`tense` | tense=`past` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF08b` | parent=`DF08b`)

**Context1:** Stepped on along a path, a hollow dome crushed into sharp flakes.

**Context2:** Stepped on along a path, a hollow dome held up without cracking.

**Target1:** The dome was eggshell.

**Target2:** The dome was hard plastic.

Review: 12w / 12w; 4w / 5w. Matched past-tense twin of `DF08b`.

### DF09a (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`hand_tearing_sheets` | `tissue_paper_vs_leather_tug` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/8, T:4/4 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Nadia tugs opposite edges of a tissue paper sheet.

**Context2:** Nadia tugs opposite edges of a leather sheet.

**Target1:** The sheet rips apart.

**Target2:** The sheet stays whole.

Review: 9w / 8w; 4w / 4w. Bare-hand tear baseline contrasting tissue paper vs leather; parent for passive `DF09f`.

### DF09b (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`hand_tearing_sheets` | `aluminum_foil_vs_vinyl_tarp_pull` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Devon pulls opposite sides of an aluminum foil ribbon apart by hand.

**Context2:** Devon pulls opposite sides of a vinyl tarp ribbon apart by hand.

**Target1:** The ribbon tears down the middle.

**Target2:** The ribbon holds intact under tension.

Review: 12w / 12w; 6w / 6w. Non-paper tear contrast between aluminum foil vs tough vinyl tarp; parent for `DF09g`.

### DF09c (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`hand_tearing_sheets` | `cheesecloth_vs_canvas_snag` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Kira yanks a snagged corner of cheesecloth off a thorn branch.

**Context2:** Kira yanks a snagged corner of canvas off a thorn branch.

**Target1:** The fabric shreds along the snag.

**Target2:** The fabric endures the pull intact.

Review: 11w / 11w; 6w / 6w. Outdoor snag contrast between loose cheesecloth vs tightly woven canvas.

### DF09d (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`hand_tearing_sheets` | `swatches_felt_vs_rubber_pull_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Pulled apart firmly by hand, the left swatch is felt and the right swatch is rubber.

**Context2:** Pulled apart firmly by hand, the right swatch is felt and the left swatch is rubber.

**Target1:** The left swatch pulls apart.

**Target2:** The right swatch pulls apart.

Review: 16w / 16w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting unwoven felt vs tough rubber; parent for `DF09e`.

### DF09e (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`hand_tearing_sheets` | `swatches_felt_vs_rubber_pull_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:5/5 | control=`mention_order` | mention_order=`secondary_first` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF09d` | parent=`DF09d`)

**Context1:** Pulled apart firmly by hand, the right swatch is rubber and the left swatch is felt.

**Context2:** Pulled apart firmly by hand, the left swatch is rubber and the right swatch is felt.

**Target1:** The left swatch pulls apart.

**Target2:** The right swatch pulls apart.

Review: 16w / 16w; 5w / 5w. Strict mention-order twin of `DF09d`, preserving every word while naming rubber first.

### DF09f (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`hand_tearing_sheets` | `tissue_paper_vs_leather_tug` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:4/4 | control=`context_voice` | context_voice=`passive` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DF09a` | parent=`DF09a`)

**Context1:** Opposite edges of a tissue paper sheet are tugged by Nadia.

**Context2:** Opposite edges of a leather sheet are tugged by Nadia.

**Target1:** The sheet rips apart.

**Target2:** The sheet stays whole.

Review: 11w / 10w; 4w / 4w. Matched passive-voice twin of `DF09a` holding targets fixed.

### DF09g (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`hand_tearing_sheets` | `aluminum_foil_vs_vinyl_tarp_pull` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/12, T:6/6 | control=`target_synonym` | target_synonym=`synonym` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DF09b` | parent=`DF09b`)

**Context1:** Devon pulls opposite sides of an aluminum foil ribbon apart by hand.

**Context2:** Devon pulls opposite sides of a vinyl tarp ribbon apart by hand.

**Target1:** The ribbon splits into two halves.

**Target2:** The ribbon remains intact under strain.

Review: 12w / 12w; 6w / 6w. Matched target-synonym twin of `DF09b` holding contexts fixed.

### DF10a (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`carrying_loads_without_ripping` | `foil_vs_canvas_books_sling` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Hugo lifts a sling of heavy books wrapped in aluminum foil.

**Context2:** Hugo lifts a sling of heavy books wrapped in canvas.

**Target1:** The sling splits under the weight.

**Target2:** The sling holds under the weight.

Review: 11w / 10w; 6w / 6w. Transit load-bearing baseline contrasting fragile aluminum foil vs tough canvas; parent for `DF10e`.

### DF10b (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`carrying_loads_without_ripping` | `plastic_wrap_vs_burlap_firewood` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:5/6 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Priya hoists a bundle of firewood inside a pouch of plastic wrap.

**Context2:** Priya hoists a bundle of firewood inside a pouch of burlap.

**Target1:** The pouch tears open midair.

**Target2:** The pouch bears the load safely.

Review: 12w / 11w; 5w / 6w. Non-paper load-bearing contrast between thin plastic wrap vs burlap with zero context negation; parent for `DF10f`.

### DF10c (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`carrying_loads_without_ripping` | `tissue_paper_vs_leather_wrenches` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Zoe carries heavy wrenches inside a tote made of tissue paper.

**Context2:** Zoe carries heavy wrenches inside a tote made of leather.

**Target1:** The bottom gives way at once.

**Target2:** The bottom stays firm underneath.

Review: 11w / 10w; 6w / 5w. Workshop tool-tote contrast between fragile tissue paper vs tough leather.

### DF10d (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`carrying_loads_without_ripping` | `sheets_towel_vs_tarp_stones_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Hauling stones across a yard, the front sheet is paper towel and the back sheet is vinyl tarp.

**Context2:** Hauling stones across a yard, the back sheet is paper towel and the front sheet is vinyl tarp.

**Target1:** The front sheet rips open.

**Target2:** The back sheet rips open.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`front` ↔ `back`) contrasting paper towel vs vinyl tarp under stone weight; parent for `DF10g`.

### DF10e (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`carrying_loads_without_ripping` | `foil_vs_canvas_books_sling` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/10, T:6/6 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DF10a` | parent=`DF10a`)

**Context1:** Hugo hoists a sling of heavy books bound in aluminum foil.

**Context2:** Hugo hoists a sling of heavy books bound in canvas.

**Target1:** The sling splits under the weight.

**Target2:** The sling holds under the weight.

Review: 11w / 10w; 6w / 6w. Matched synonym-predicate twin of `DF10a` holding targets fixed.

### DF10f (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`carrying_loads_without_ripping` | `plastic_wrap_vs_burlap_firewood` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/11, T:7/6 | control=`target_form` | target_form=`negated` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF10b` | parent=`DF10b`)

**Context1:** Priya hoists a bundle of firewood inside a pouch of plastic wrap.

**Context2:** Priya hoists a bundle of firewood inside a pouch of burlap.

**Target1:** The pouch does not carry the bundle.

**Target2:** The pouch does not tear open.

Review: 12w / 11w; 7w / 6w. Matched negated-target twin of `DF10b` with zero negation in contexts.

### DF10g (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`carrying_loads_without_ripping` | `sheets_towel_vs_tarp_stones_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:7/7 | control=`target_polarity` | target_polarity=`converse` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF10d` | parent=`DF10d`)

**Context1:** Hauling stones across a yard, the front sheet is paper towel and the back sheet is vinyl tarp.

**Context2:** Hauling stones across a yard, the back sheet is paper towel and the front sheet is vinyl tarp.

**Target1:** The back sheet keeps the stones aloft.

**Target2:** The front sheet keeps the stones aloft.

Review: 18w / 18w; 7w / 7w. Matched target-polarity converse of `DF10d` querying the vinyl tarp sheet on identical contexts.

### DF11a (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`wet_weakening_of_paper_and_cardboard` | `soaked_cardboard_vs_plastic_crate` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/14, T:5/5 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Left soaked in rain, a cardboard crate is lifted full of canned soup.

**Context2:** Left soaked in rain, a hard plastic crate is lifted full of canned soup.

**Target1:** The soaked crate gives way.

**Target2:** The soaked crate holds firm.

Review: 13w / 14w; 5w / 5w. Wet-weakening baseline contrasting soaked cardboard vs soaked hard plastic crate; parent for `DF11e`.

### DF11b (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`wet_weakening_of_paper_and_cardboard` | `dry_vs_soaked_paper_bag_apples` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/5 | tier=`simple_baseline` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Jude picks up a dry paper bag packed with apples.

**Context2:** Jude picks up a soaked paper bag packed with apples.

**Target1:** The bag carries the apples safely.

**Target2:** The bag rips open underneath.

Review: 10w / 10w; 6w / 5w. Same-material wet-weakening contrast between dry vs soaked paper bag with zero context negation; parent for `DF11f`.

### DF11c (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`wet_weakening_of_paper_and_cardboard` | `soaked_towel_vs_cotton_twist` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`simple_baseline` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Mina twists a soaked square of paper towel between both hands.

**Context2:** Mina twists a soaked square of cotton cloth between both hands.

**Target1:** The square shreds into pieces.

**Target2:** The square stays whole throughout.

Review: 11w / 11w; 5w / 5w. Household wringing contrast between soaked paper towel vs soaked cotton cloth; parent for past-tense `DF11g`.

### DF11d (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`wet_weakening_of_paper_and_cardboard` | `boxes_dry_vs_soaked_cardboard_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | tier=`binding_control` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Loaded with books on a porch, the left cardboard box is dry and the right cardboard box is soaked.

**Context2:** Loaded with books on a porch, the right cardboard box is dry and the left cardboard box is soaked.

**Target1:** The right box collapses under load.

**Target2:** The left box collapses under load.

Review: 19w / 19w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) contrasting dry vs soaked cardboard boxes; parent for `DF11h`.

### DF11e (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`wet_weakening_of_paper_and_cardboard` | `soaked_cardboard_vs_plastic_crate` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:12/13, T:5/5 | control=`synonym_predicate` | synonym_predicate=`synonym` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF11a` | parent=`DF11a`)

**Context1:** Drenched by rain, a cardboard crate gets raised full of canned soup.

**Context2:** Drenched by rain, a hard plastic crate gets raised full of canned soup.

**Target1:** The soaked crate gives way.

**Target2:** The soaked crate holds firm.

Review: 12w / 13w; 5w / 5w. Matched synonym-predicate twin of `DF11a` holding targets fixed.

### DF11f (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`wet_weakening_of_paper_and_cardboard` | `dry_vs_soaked_paper_bag_apples` | design=`state_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/7 | control=`target_form` | target_form=`negated` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DF11b` | parent=`DF11b`)

**Context1:** Jude picks up a dry paper bag packed with apples.

**Context2:** Jude picks up a soaked paper bag packed with apples.

**Target1:** The bag does not tear apart.

**Target2:** The bag does not support the apples.

Review: 10w / 10w; 6w / 7w. Matched negated-target twin of `DF11b` with zero negation in contexts.

### DF11g (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`wet_weakening_of_paper_and_cardboard` | `soaked_towel_vs_cotton_twist` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | control=`tense` | tense=`past` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF11c` | parent=`DF11c`)

**Context1:** Mina twisted a soaked square of paper towel between both hands.

**Context2:** Mina twisted a soaked square of cotton cloth between both hands.

**Target1:** The square shredded into pieces.

**Target2:** The square stayed whole throughout.

Review: 11w / 11w; 5w / 5w. Matched past-tense twin of `DF11c`.

### DF11h (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`wet_weakening_of_paper_and_cardboard` | `boxes_dry_vs_soaked_cardboard_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:6/6 | control=`target_polarity` | target_polarity=`converse` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DF11d` | parent=`DF11d`)

**Context1:** Loaded with books on a porch, the left cardboard box is dry and the right cardboard box is soaked.

**Context2:** Loaded with books on a porch, the right cardboard box is dry and the left cardboard box is soaked.

**Target1:** The left box supports the books.

**Target2:** The right box supports the books.

Review: 19w / 19w; 6w / 6w. Matched target-polarity converse of `DF11d` querying the dry cardboard box on identical contexts.

### DF12a (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`reverse_tear_strength_diagnosis` | `sheet_tug_tissue_vs_leather_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:6/5 | tier=`simple_baseline` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Tugged from opposite edges by hand, a sheet rips straight down the middle.

**Context2:** Tugged from opposite edges by hand, a sheet stays whole under the pull.

**Target1:** The sheet consists of tissue paper.

**Target2:** The sheet consists of leather.

Review: 13w / 13w; 6w / 5w. Reverse material diagnosis from hand-tearing vs holding whole; parent for `DF12f`.

### DF12b (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`reverse_tear_strength_diagnosis` | `crate_rain_cardboard_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:4/5 | tier=`simple_baseline` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Loaded with groceries after a rainstorm, a crate sags and splits along its base.

**Context2:** Loaded with groceries after a rainstorm, a crate stays rigid and holds firm.

**Target1:** The crate uses cardboard.

**Target2:** The crate uses hard plastic.

Review: 14w / 13w; 4w / 5w. Reverse material diagnosis from rain-soaked collapse vs holding firm; parent for past-tense `DF12g`.

### DF12c (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`reverse_tear_strength_diagnosis` | `sling_tools_tear_reverse` | design=`outcome_swap__property_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:4/4 | tier=`simple_baseline` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`anonymous_substance`)

**Context1:** Filled with heavy tools and raised, a sling splits right down its middle.

**Context2:** Filled with heavy tools and raised, a sling carries the full load intact.

**Target1:** The sling tears easily.

**Target2:** The sling resists tearing.

Review: 13w / 13w; 4w / 4w. Anonymous-substance reverse diagnostic on tear-prone vs tear-resistant sling.

### DF12d (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`reverse_tear_strength_diagnosis` | `bags_wet_weakening_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:6/6 | tier=`binding_control` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`anonymous_substance`)

**Context1:** Drenched in rain with fruit inside, the left bag rips open while the right bag holds firm.

**Context2:** Drenched in rain with fruit inside, the right bag rips open while the left bag holds firm.

**Target1:** The left bag weakens when wet.

**Target2:** The right bag weakens when wet.

Review: 17w / 17w; 6w / 6w. Exact word-bag swap (`left` ↔ `right`) anonymous reverse diagnostic on wet weakening; parent for `DF12e`.

### DF12e (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`reverse_tear_strength_diagnosis` | `bags_wet_weakening_reverse_swap` | design=`role_swap__variable_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:17/17, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`anonymous_substance` | matched=`DF12d` | parent=`DF12d`)

**Context1:** Drenched in rain with fruit inside, the right bag holds firm while the left bag rips open.

**Context2:** Drenched in rain with fruit inside, the left bag holds firm while the right bag rips open.

**Target1:** The left bag weakens when wet.

**Target2:** The right bag weakens when wet.

Review: 17w / 17w; 6w / 6w. Strict mention-order twin of `DF12d`, preserving every word while naming the stronger wet bag first.

### DF12f (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`reverse_tear_strength_diagnosis` | `sheet_tug_tissue_vs_leather_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:13/13, T:5/4 | control=`target_synonym` | target_synonym=`synonym` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DF12a` | parent=`DF12a`)

**Context1:** Tugged from opposite edges by hand, a sheet rips straight down the middle.

**Context2:** Tugged from opposite edges by hand, a sheet stays whole under the pull.

**Target1:** Tissue paper forms the sheet.

**Target2:** Leather forms the sheet.

Review: 13w / 13w; 5w / 4w. Matched target-synonym twin of `DF12a` holding contexts fixed.

### DF12g (skill=`tear_and_pull_resistance_and_wet_weakening` | sub=`reverse_tear_strength_diagnosis` | `crate_rain_cardboard_vs_plastic_reverse` | design=`outcome_swap__substance_swap` | dir=`reverse_diagnostic` | review=`unreviewed` | words=C:14/13, T:4/5 | control=`tense` | tense=`past` | setting=`nature` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF12b` | parent=`DF12b`)

**Context1:** Loaded with groceries after a rainstorm, a crate sagged and split along its base.

**Context2:** Loaded with groceries after a rainstorm, a crate stayed rigid and held firm.

**Target1:** The crate used cardboard.

**Target2:** The crate used hard plastic.

Review: 14w / 13w; 4w / 5w. Matched past-tense twin of `DF12b`.

### DF13a (skill=`deformability_and_fracture_dissociation` | sub=`hard_and_rigid_vs_shatterproof` | `drop_shatter_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`DF13` | row_factor=`aligned` | column_factor=`correct_first` | matched=`DF13b`)

**Context1:** Dropped onto concrete, the left piece is thin eggshell and the right piece is heavy steel.

**Context2:** Dropped onto concrete, the right piece is thin eggshell and the left piece is heavy steel.

**Target1:** The left piece shatters on impact.

**Target2:** The right piece shatters on impact.

Review: 16w / 16w; 6w / 6w. Grid `DF13` aligned cell (`thin` aligns with shattering, `heavy` with surviving), correct entity first; parent for `DF13e`.

### DF13b (skill=`deformability_and_fracture_dissociation` | sub=`hard_and_rigid_vs_shatterproof` | `drop_shatter_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`DF13` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`DF13a`)

**Context1:** Dropped onto concrete, the left piece is heavy ceramic and the right piece is light rubber.

**Context2:** Dropped onto concrete, the right piece is heavy ceramic and the left piece is light rubber.

**Target1:** The left piece shatters on impact.

**Target2:** The right piece shatters on impact.

Review: 16w / 16w; 6w / 6w. Grid `DF13` conflicting cell (`heavy` conflicts with shattering, `light` with surviving), correct entity first; parent for `DF13f`.

### DF13c (skill=`deformability_and_fracture_dissociation` | sub=`hard_and_rigid_vs_shatterproof` | `hard_glass_vs_soft_silicone_cup` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Caleb knocks a hard glass cup off a counter onto concrete.

**Context2:** Caleb knocks a soft silicone cup off a counter onto concrete.

**Target1:** The cup breaks into shards.

**Target2:** The cup stays in one piece.

Review: 11w / 11w; 5w / 6w. Single-entity conflicting dissociation contrasting hard glass vs soft silicone cup; parent for passive `DF13g`.

### DF13d (skill=`deformability_and_fracture_dissociation` | sub=`hard_and_rigid_vs_shatterproof` | `heavy_slate_vs_light_plastic_plate` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** A heavy slate plate falls off a picnic bench onto concrete.

**Context2:** A light hard plastic plate falls off a picnic bench onto concrete.

**Target1:** The plate splits into fragments.

**Target2:** The plate remains whole.

Review: 11w / 12w; 5w / 4w. Single-entity conflicting dissociation contrasting heavy slate vs light hard plastic plate; parent for `DF13h`.

### DF13e (skill=`deformability_and_fracture_dissociation` | sub=`hard_and_rigid_vs_shatterproof` | `drop_shatter_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`household` | matter_class=`rigid_solid` | material_evidence=`named_substance` | grid=`DF13` | row_factor=`aligned` | column_factor=`correct_second` | matched=`DF13a` | parent=`DF13a`)

**Context1:** Dropped onto concrete, the right piece is heavy steel and the left piece is thin eggshell.

**Context2:** Dropped onto concrete, the left piece is heavy steel and the right piece is thin eggshell.

**Target1:** The left piece shatters on impact.

**Target2:** The right piece shatters on impact.

Review: 16w / 16w; 6w / 6w. Grid `DF13` aligned mention-order twin of `DF13a`, preserving every word while naming thin eggshell second.

### DF13f (skill=`deformability_and_fracture_dissociation` | sub=`hard_and_rigid_vs_shatterproof` | `drop_shatter_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`DF13` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`DF13b` | parent=`DF13b`)

**Context1:** Dropped onto concrete, the right piece is light rubber and the left piece is heavy ceramic.

**Context2:** Dropped onto concrete, the left piece is light rubber and the right piece is heavy ceramic.

**Target1:** The left piece shatters on impact.

**Target2:** The right piece shatters on impact.

Review: 16w / 16w; 6w / 6w. Grid `DF13` conflicting mention-order twin of `DF13b`, preserving every word while naming heavy ceramic second.

### DF13g (skill=`deformability_and_fracture_dissociation` | sub=`hard_and_rigid_vs_shatterproof` | `hard_glass_vs_soft_silicone_cup` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:13/13, T:5/6 | control=`context_voice` | context_voice=`passive` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF13c` | parent=`DF13c`)

**Context1:** A hard glass cup is knocked off a counter onto concrete by Caleb.

**Context2:** A soft silicone cup is knocked off a counter onto concrete by Caleb.

**Target1:** The cup breaks into shards.

**Target2:** The cup stays in one piece.

Review: 13w / 13w; 5w / 6w. Matched passive-voice twin of `DF13c` holding targets fixed.

### DF13h (skill=`deformability_and_fracture_dissociation` | sub=`hard_and_rigid_vs_shatterproof` | `heavy_slate_vs_light_plastic_plate` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/12, T:5/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DF13d` | parent=`DF13d`)

**Context1:** A heavy slate plate tumbles off a picnic bench onto concrete.

**Context2:** A light hard plastic plate tumbles off a picnic bench onto concrete.

**Target1:** The plate splits into fragments.

**Target2:** The plate remains whole.

Review: 11w / 12w; 5w / 4w. Matched synonym-predicate twin of `DF13d` holding targets fixed.

### DF14a (skill=`deformability_and_fracture_dissociation` | sub=`thin_flexible_sheet_vs_easy_to_tear` | `thin_leather_vs_thick_felt_tug` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:4/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Nadia tugs opposite edges of a thin leather patch.

**Context2:** Nadia tugs opposite edges of a thick felt patch.

**Target1:** The patch holds whole.

**Target2:** The patch pulls apart.

Review: 9w / 9w; 4w / 4w. Thickness-vs-tear dissociation contrasting thin leather vs thick felt; parent for `DF14e`.

### DF14b (skill=`deformability_and_fracture_dissociation` | sub=`thin_flexible_sheet_vs_easy_to_tear` | `thin_tarp_vs_thick_towel_wrenches` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:5/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Devon hoists heavy wrenches in a sling of thin vinyl tarp.

**Context2:** Devon hoists heavy wrenches in a sling of thick paper towel.

**Target1:** The sling supports the weight.

**Target2:** The sling rips open underneath.

Review: 11w / 11w; 5w / 5w. Load-bearing thickness dissociation contrasting thin vinyl tarp vs thick paper towel with zero context negation; parent for `DF14f`.

### DF14c (skill=`deformability_and_fracture_dissociation` | sub=`thin_flexible_sheet_vs_easy_to_tear` | `thin_rubber_vs_thick_cheesecloth_hook` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** Ines yanks a thin rubber flap off a fence hook.

**Context2:** Ines yanks a thick cheesecloth flap off a fence hook.

**Target1:** The flap survives the tug intact.

**Target2:** The flap shreds across the hook.

Review: 10w / 10w; 6w / 6w. Snag-pull dissociation contrasting thin rubber vs thick cheesecloth; parent for past-tense `DF14h`.

### DF14d (skill=`deformability_and_fracture_dissociation` | sub=`thin_flexible_sheet_vs_easy_to_tear` | `pouches_thin_canvas_vs_thick_tissue_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:5/5 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Carrying oranges from a stand, the front pouch is thin canvas and the back pouch is thick tissue paper.

**Context2:** Carrying oranges from a stand, the back pouch is thin canvas and the front pouch is thick tissue paper.

**Target1:** The back pouch splits open.

**Target2:** The front pouch splits open.

Review: 19w / 19w; 5w / 5w. Exact word-bag swap (`front` ↔ `back`) contrasting thin canvas vs thick tissue paper pouches; parent for `DF14g`.

### DF14e (skill=`deformability_and_fracture_dissociation` | sub=`thin_flexible_sheet_vs_easy_to_tear` | `thin_leather_vs_thick_felt_tug` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:9/9, T:4/5 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`household` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF14a` | parent=`DF14a`)

**Context1:** Nadia tugs opposite edges of a thin leather patch.

**Context2:** Nadia tugs opposite edges of a thick felt patch.

**Target1:** The patch stays intact.

**Target2:** The patch tears in two.

Review: 9w / 9w; 4w / 5w. Matched target-synonym twin of `DF14a` holding contexts fixed.

### DF14f (skill=`deformability_and_fracture_dissociation` | sub=`thin_flexible_sheet_vs_easy_to_tear` | `thin_tarp_vs_thick_towel_wrenches` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/7 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF14b` | parent=`DF14b`)

**Context1:** Devon hoists heavy wrenches in a sling of thin vinyl tarp.

**Context2:** Devon hoists heavy wrenches in a sling of thick paper towel.

**Target1:** The sling does not tear apart.

**Target2:** The sling does not carry the weight.

Review: 11w / 11w; 6w / 7w. Matched negated-target twin of `DF14b` with zero negation in contexts.

### DF14g (skill=`deformability_and_fracture_dissociation` | sub=`thin_flexible_sheet_vs_easy_to_tear` | `pouches_thin_canvas_vs_thick_tissue_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:19/19, T:7/7 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`street_transit` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DF14d` | parent=`DF14d`)

**Context1:** Carrying oranges from a stand, the front pouch is thin canvas and the back pouch is thick tissue paper.

**Context2:** Carrying oranges from a stand, the back pouch is thin canvas and the front pouch is thick tissue paper.

**Target1:** The front pouch keeps the oranges safe.

**Target2:** The back pouch keeps the oranges safe.

Review: 19w / 19w; 7w / 7w. Matched target-polarity converse of `DF14d` querying the thin canvas pouch on identical contexts.

### DF14h (skill=`deformability_and_fracture_dissociation` | sub=`thin_flexible_sheet_vs_easy_to_tear` | `thin_rubber_vs_thick_cheesecloth_hook` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/10, T:6/6 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`playground_sport` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF14c` | parent=`DF14c`)

**Context1:** Ines yanked a thin rubber flap off a fence hook.

**Context2:** Ines yanked a thick cheesecloth flap off a fence hook.

**Target1:** The flap survived the tug intact.

**Target2:** The flap shredded across the hook.

Review: 10w / 10w; 6w / 6w. Matched past-tense twin of `DF14c`.

### DF15a (skill=`deformability_and_fracture_dissociation` | sub=`metal_cue_vs_tearing_and_yielding` | `metal_foil_vs_soft_rubber_tug` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/4 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Hugo tugs opposite ends of a metal aluminum foil band.

**Context2:** Hugo tugs opposite ends of a soft rubber band.

**Target1:** The band tears in two.

**Target2:** The band stays intact.

Review: 10w / 9w; 5w / 4w. Metal-cue tear dissociation contrasting metal aluminum foil vs soft rubber; parent for `DF15e`.

### DF15b (skill=`deformability_and_fracture_dissociation` | sub=`metal_cue_vs_tearing_and_yielding` | `metal_foil_vs_soft_canvas_books` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:4/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Priya picks up heavy books bundled inside metal aluminum foil.

**Context2:** Priya picks up heavy books bundled inside soft canvas.

**Target1:** The bundle splits apart.

**Target2:** The bundle holds the books.

Review: 10w / 9w; 4w / 5w. Metal-cue load dissociation contrasting aluminum foil vs soft canvas with zero context negation; parent for `DF15f`.

### DF15c (skill=`deformability_and_fracture_dissociation` | sub=`metal_cue_vs_tearing_and_yielding` | `metal_copper_vs_rigid_chalk_bend` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/5 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance`)

**Context1:** Jude bends a slender metal copper rod sharply between both hands.

**Context2:** Jude bends a slender rigid chalk rod sharply between both hands.

**Target1:** The rod curves in one piece.

**Target2:** The rod snaps into halves.

Review: 11w / 11w; 6w / 5w. Ductile-metal vs brittle-mineral dissociation on matched slender rods; parent for past-tense `DF15g`.

### DF15d (skill=`deformability_and_fracture_dissociation` | sub=`metal_cue_vs_tearing_and_yielding` | `ribbons_metal_foil_vs_soft_leather_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:17/17, T:5/5 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`playground_sport` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Yanked by hand, the left ribbon is metal aluminum foil and the right ribbon is soft leather.

**Context2:** Yanked by hand, the right ribbon is metal aluminum foil and the left ribbon is soft leather.

**Target1:** The left ribbon rips apart.

**Target2:** The right ribbon rips apart.

Review: 17w / 17w; 5w / 5w. Exact word-bag swap (`left` ↔ `right`) contrasting metal aluminum foil vs soft leather ribbons.

### DF15e (skill=`deformability_and_fracture_dissociation` | sub=`metal_cue_vs_tearing_and_yielding` | `metal_foil_vs_soft_rubber_tug` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:5/4 | control=`synonym_predicate` | synonym_predicate=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DF15a` | parent=`DF15a`)

**Context1:** Hugo pulls opposite ends of a metal aluminum foil band.

**Context2:** Hugo pulls opposite ends of a soft rubber band.

**Target1:** The band tears in two.

**Target2:** The band stays intact.

Review: 10w / 9w; 5w / 4w. Matched synonym-predicate twin of `DF15a` holding targets fixed.

### DF15f (skill=`deformability_and_fracture_dissociation` | sub=`metal_cue_vs_tearing_and_yielding` | `metal_foil_vs_soft_canvas_books` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:10/9, T:7/6 | control=`target_form` | target_form=`negated` | cue_alignment=`conflicting` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DF15b` | parent=`DF15b`)

**Context1:** Priya picks up heavy books bundled inside metal aluminum foil.

**Context2:** Priya picks up heavy books bundled inside soft canvas.

**Target1:** The bundle does not bear the books.

**Target2:** The bundle does not rip open.

Review: 10w / 9w; 7w / 6w. Matched negated-target twin of `DF15b` with zero negation in contexts.

### DF15g (skill=`deformability_and_fracture_dissociation` | sub=`metal_cue_vs_tearing_and_yielding` | `metal_copper_vs_rigid_chalk_bend` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:11/11, T:6/5 | control=`tense` | cue_alignment=`conflicting` | tense=`past` | setting=`nature` | matter_class=`rigid_solid` | material_evidence=`named_substance` | matched=`DF15c` | parent=`DF15c`)

**Context1:** Jude bent a slender metal copper rod sharply between both hands.

**Context2:** Jude bent a slender rigid chalk rod sharply between both hands.

**Target1:** The rod curved in one piece.

**Target2:** The rod snapped into halves.

Review: 11w / 11w; 6w / 5w. Matched past-tense twin of `DF15c`.

### DF16a (skill=`deformability_and_fracture_dissociation` | sub=`dry_strength_and_rigidity_vs_wet_collapse` | `carrier_wet_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | tier=`dissociation` | cue_alignment=`aligned` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | grid=`DF16` | row_factor=`aligned` | column_factor=`correct_first` | matched=`DF16b`)

**Context1:** Soaked carrying cans, the left carrier is stiff hard plastic and the right carrier is flimsy tissue paper.

**Context2:** Soaked carrying cans, the right carrier is stiff hard plastic and the left carrier is flimsy tissue paper.

**Target1:** The left carrier holds the cans.

**Target2:** The right carrier holds the cans.

Review: 18w / 18w; 6w / 6w. Grid `DF16` aligned cell (`stiff` aligns with holding, `flimsy` with collapsing), correct entity first; parent for `DF16e`.

### DF16b (skill=`deformability_and_fracture_dissociation` | sub=`dry_strength_and_rigidity_vs_wet_collapse` | `carrier_wet_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | grid=`DF16` | row_factor=`conflicting` | column_factor=`correct_first` | matched=`DF16a`)

**Context1:** Soaked carrying cans, the left carrier is soft canvas and the right carrier is stiff cardboard.

**Context2:** Soaked carrying cans, the right carrier is soft canvas and the left carrier is stiff cardboard.

**Target1:** The left carrier holds the cans.

**Target2:** The right carrier holds the cans.

Review: 16w / 16w; 6w / 6w. Grid `DF16` conflicting cell (`soft` conflicts with holding, `stiff` with collapsing when wet), correct entity first; parent for `DF16f`.

### DF16c (skill=`deformability_and_fracture_dissociation` | sub=`dry_strength_and_rigidity_vs_wet_collapse` | `dry_held_cardboard_vs_plastic_soaked` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:5/6 | tier=`dissociation` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance`)

**Context1:** After holding heavy books dry, a cardboard carton gets soaked in rain before Omar lifts it.

**Context2:** After holding heavy books dry, a hard plastic carton gets soaked in rain before Omar lifts it.

**Target1:** The carton gives way underneath.

**Target2:** The carton carries the books intact.

Review: 16w / 17w; 5w / 6w. Misleading dry-strength premise contrasting soaked cardboard vs soaked hard plastic carton; parent for `DF16g`.

### DF16d (skill=`deformability_and_fracture_dissociation` | sub=`dry_strength_and_rigidity_vs_wet_collapse` | `holders_stiff_cardboard_vs_limp_tarp_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | tier=`binding_control` | cue_alignment=`conflicting` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance`)

**Context1:** Drenched with firewood inside, the front holder is stiff cardboard and the back holder is limp vinyl tarp.

**Context2:** Drenched with firewood inside, the back holder is stiff cardboard and the front holder is limp vinyl tarp.

**Target1:** The front holder tears apart.

**Target2:** The back holder tears apart.

Review: 18w / 18w; 5w / 5w. Exact word-bag swap (`front` ↔ `back`) contrasting drenched stiff cardboard vs limp vinyl tarp; parent for `DF16h`.

### DF16e (skill=`deformability_and_fracture_dissociation` | sub=`dry_strength_and_rigidity_vs_wet_collapse` | `carrier_wet_aligned` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`aligned` | setting=`street_transit` | matter_class=`cross_class` | material_evidence=`named_substance` | supplement=`dissociation` | grid=`DF16` | row_factor=`aligned` | column_factor=`correct_second` | matched=`DF16a` | parent=`DF16a`)

**Context1:** Soaked carrying cans, the right carrier is flimsy tissue paper and the left carrier is stiff hard plastic.

**Context2:** Soaked carrying cans, the left carrier is flimsy tissue paper and the right carrier is stiff hard plastic.

**Target1:** The left carrier holds the cans.

**Target2:** The right carrier holds the cans.

Review: 18w / 18w; 6w / 6w. Grid `DF16` aligned mention-order twin of `DF16a`, preserving every word while naming stiff hard plastic second.

### DF16f (skill=`deformability_and_fracture_dissociation` | sub=`dry_strength_and_rigidity_vs_wet_collapse` | `carrier_wet_conflicting` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:16/16, T:6/6 | control=`mention_order` | mention_order=`secondary_first` | cue_alignment=`conflicting` | setting=`nature` | matter_class=`flexible_solid` | material_evidence=`named_substance` | supplement=`dissociation` | grid=`DF16` | row_factor=`conflicting` | column_factor=`correct_second` | matched=`DF16b` | parent=`DF16b`)

**Context1:** Soaked carrying cans, the right carrier is stiff cardboard and the left carrier is soft canvas.

**Context2:** Soaked carrying cans, the left carrier is stiff cardboard and the right carrier is soft canvas.

**Target1:** The left carrier holds the cans.

**Target2:** The right carrier holds the cans.

Review: 16w / 16w; 6w / 6w. Grid `DF16` conflicting mention-order twin of `DF16b`, preserving every word while naming soft canvas second.

### DF16g (skill=`deformability_and_fracture_dissociation` | sub=`dry_strength_and_rigidity_vs_wet_collapse` | `dry_held_cardboard_vs_plastic_soaked` | design=`material_swap__concept_swap` | dir=`forward` | review=`unreviewed` | words=C:16/17, T:5/6 | control=`target_synonym` | target_synonym=`synonym` | cue_alignment=`conflicting` | setting=`workshop_shipping` | matter_class=`cross_class` | material_evidence=`named_substance` | matched=`DF16c` | parent=`DF16c`)

**Context1:** After holding heavy books dry, a cardboard carton gets soaked in rain before Omar lifts it.

**Context2:** After holding heavy books dry, a hard plastic carton gets soaked in rain before Omar lifts it.

**Target1:** The soaked carton collapses below.

**Target2:** The soaked carton bears the load.

Review: 16w / 17w; 5w / 6w. Matched target-synonym twin of `DF16c` holding contexts fixed.

### DF16h (skill=`deformability_and_fracture_dissociation` | sub=`dry_strength_and_rigidity_vs_wet_collapse` | `holders_stiff_cardboard_vs_limp_tarp_swap` | design=`role_swap__variable_swap` | dir=`forward` | review=`unreviewed` | words=C:18/18, T:5/5 | control=`target_polarity` | target_polarity=`converse` | cue_alignment=`conflicting` | setting=`household` | matter_class=`flexible_solid` | material_evidence=`named_substance` | matched=`DF16d` | parent=`DF16d`)

**Context1:** Drenched with firewood inside, the front holder is stiff cardboard and the back holder is limp vinyl tarp.

**Context2:** Drenched with firewood inside, the back holder is stiff cardboard and the front holder is limp vinyl tarp.

**Target1:** The back holder stays firm.

**Target2:** The front holder stays firm.

Review: 18w / 18w; 5w / 5w. Matched target-polarity converse of `DF16d` querying the limp vinyl tarp holder on identical contexts.
