# Volume family draft — Option 1 sub-scenario hierarchy (56 pairs)

Unscored design draft for adding `volume` as the 3rd family in `size` (`1d_extent`, `area`, `volume`).

- **Weighting (Option 1 — no schema change):** `category (size) → family (volume, 1/3) → skill_id (1/12 each) → scenario_group_id (1 sub-scenario = 1 group, equal weight within skill) → contrast_design_id → pair_id`.
- **Scope:** Qualitative 3D occupied space and interior capacity (no digits or numeric arithmetic).
- **Length caps:** Contexts `<= 20` words (`|C1 - C2| <= 2`); targets `<= 12` words (`|T1 - T2| <= 2`).
- **Inventory:** 4 skills, 15 balanced sub-scenarios (`scenario_group_id`), 56 minimal pairs.

## Skill & sub-scenario overview

| Skill (`skill_id`) | Sub-scenarios (`scenario_group_id`) | Sub-scenario share of skill | IDs | Pairs |
| --- | --- | ---: | --- | ---: |
| `dimension_volume` | `prism_dimensions`, `cylinder_dimensions`, `similar_3d_shapes` | 1/3 each | `S09a–o` | 15 |
| `capacity_and_transfer` | `pour_transfer`, `depth_compensation`, `unit_filling` | 1/3 each | `S10a–n` | 14 |
| `volume_conservation` | `liquid_pour_conservation`, `clay_reshaping`, `butter_block_slicing`, `cube_restacking` | 1/4 each | `S11a–n` | 14 |
| `volume_dissociation` | `wall_thickness_capacity`, `volume_vs_surface_area`, `container_height_vs_liquid`, `weight_vs_displacement`, `fullness_vs_liquid_volume` | 1/5 each | `S12a–m` | 13 |
| **Total** | **15 sub-scenarios** | | | **56** |

---

## Skill 1: `dimension_volume` (`S09a–o`, 3 sub-scenarios, 15 pairs)

### Sub-scenario 1.1: `prism_dimensions` (7 pairs)

### S09a (`prism_dimensions` | `role_swap__concept_swap` | `forward` | `geometric_reasoning` | `target_order=B_A` | `clause_order=matching_first` | `comparative=taller` | `matched=S09b,S09e,S09f`)
- **C1:** Two solid rectangular blocks share the same length and width. The walnut block is taller than the birch block.
- **C2:** Two solid rectangular blocks share the same length and width. The birch block is taller than the walnut block.
- **T1:** The birch block's volume is smaller than the walnut block's.
- **T2:** The birch block's volume is larger than the walnut block's.
- **Notes:** Exact word-bag swap in contexts; reversed target subject (`birch` first).

### S09b (`prism_dimensions` | `role_swap__concept_swap` | `forward` | `geometric_reasoning` | `target_order=A_B` | `matched=S09a`)
- **C1:** Two solid rectangular blocks share the same length and width. The walnut block is taller than the birch block.
- **C2:** Two solid rectangular blocks share the same length and width. The birch block is taller than the walnut block.
- **T1:** The walnut block's volume is larger than the birch block's.
- **T2:** The walnut block's volume is smaller than the birch block's.
- **Notes:** Matched `A_B` target-subject twin of `S09a`.

### S09c (`prism_dimensions` | `role_swap__variable_swap` | `forward` | `geometric_reasoning` | `clause_order=comparison_first`)
- **C1:** The ivory bar is thinner than the green bar; these two solid rectangular soap bars match in length and height.
- **C2:** The green bar is thinner than the ivory bar; these two solid rectangular soap bars match in length and height.
- **T1:** The green bar contains more soap than the ivory bar.
- **T2:** The ivory bar contains more soap than the green bar.
- **Notes:** Comparison-first clause order; exact word-bag swap in both contexts and targets; negative cue `thinner`.

### S09d (`prism_dimensions` | `polarity_flip__concept_swap` | `reverse_diagnostic` | `geometric_reasoning`)
- **C1:** For two solid rectangular slabs of equal length and width, the slate slab occupies less space than the marble slab.
- **C2:** For two solid rectangular slabs of equal length and width, the slate slab occupies more space than the marble slab.
- **T1:** The slate slab is thinner than the marble slab.
- **T2:** The slate slab is thicker than the marble slab.
- **Notes:** Reverse diagnostic from comparative volume to the uncontrolled axis.

### S09e (`prism_dimensions` | `role_swap__concept_swap` | `forward` | `geometric_reasoning` | `clause_order=comparison_first` | `matched=S09a`)
- **C1:** The walnut block is taller than the birch block; these two solid rectangular blocks share equal length and width.
- **C2:** The birch block is taller than the walnut block; these two solid rectangular blocks share equal length and width.
- **T1:** The birch block's volume is smaller than the walnut block's.
- **T2:** The birch block's volume is larger than the walnut block's.
- **Notes:** Matched `clause_order` twin of `S09a` (comparison before controlled dimensions, identical targets).

### S09f (`prism_dimensions` | `role_swap__concept_swap` | `forward` | `geometric_reasoning` | `comparative=shorter` | `matched=S09a`)
- **C1:** Two solid rectangular blocks share the same length and width. The birch block is shorter than the walnut block.
- **C2:** Two solid rectangular blocks share the same length and width. The walnut block is shorter than the birch block.
- **T1:** The birch block's volume is smaller than the walnut block's.
- **T2:** The birch block's volume is larger than the walnut block's.
- **Notes:** Matched comparative-polarity twin of `S09a` (`shorter` replaces `taller`, subjects reversed, identical targets).

### S09g (`prism_dimensions` | `base_area_role_swap__variable_swap` | `forward` | `geometric_reasoning`)
- **C1:** The brass prism is shorter than the copper prism, while the two solid upright prisms share equal base area.
- **C2:** The copper prism is shorter than the brass prism, while the two solid upright prisms share equal base area.
- **T1:** The copper prism occupies more space than the brass prism.
- **T2:** The brass prism occupies more space than the copper prism.
- **Notes:** Bridges 2D `area` to 3D `volume` via equal base area; exact word-bag swap in contexts and targets.

### Sub-scenario 1.2: `cylinder_dimensions` (4 pairs)

### S09h (`cylinder_dimensions` | `role_swap__concept_swap` | `forward` | `geometric_reasoning` | `target_order=B_A` | `matched=S09i`)
- **C1:** Ana's and Ben's solid cylindrical candles stand equally tall, and Ana's candle is wider than Ben's candle.
- **C2:** Ana's and Ben's solid cylindrical candles stand equally tall, and Ben's candle is wider than Ana's candle.
- **T1:** Ben's candle takes up less space than Ana's candle.
- **T2:** Ben's candle takes up more space than Ana's candle.
- **Notes:** Circular cross-section 3D scaling with reversed target subject.

### S09i (`cylinder_dimensions` | `role_swap__concept_swap` | `forward` | `geometric_reasoning` | `target_order=A_B` | `matched=S09h`)
- **C1:** Ana's and Ben's solid cylindrical candles stand equally tall, and Ana's candle is wider than Ben's candle.
- **C2:** Ana's and Ben's solid cylindrical candles stand equally tall, and Ben's candle is wider than Ana's candle.
- **T1:** Ana's candle takes up more space than Ben's candle.
- **T2:** Ana's candle takes up less space than Ben's candle.
- **Notes:** Matched `A_B` target-subject twin of `S09h`.

### S09j (`cylinder_dimensions` | `role_swap__variable_swap` | `forward` | `geometric_reasoning`)
- **C1:** Matching in diameter, the solid cylindrical cedar dowel is longer than the solid cylindrical ash dowel.
- **C2:** Matching in diameter, the solid cylindrical ash dowel is longer than the solid cylindrical cedar dowel.
- **T1:** The cedar dowel takes up more room than the ash dowel.
- **T2:** The ash dowel takes up more room than the cedar dowel.
- **Notes:** Cylindrical length scaling with fixed diameter; exact word-bag swap in both contexts and targets.

### S09k (`cylinder_dimensions` | `polarity_flip__concept_swap` | `reverse_diagnostic` | `geometric_reasoning`)
- **C1:** Two solid cylindrical metal rods share equal length, and the brass rod occupies less space than the steel rod.
- **C2:** Two solid cylindrical metal rods share equal length, and the brass rod occupies more space than the steel rod.
- **T1:** The brass rod is narrower than the steel rod.
- **T2:** The brass rod is wider than the steel rod.
- **Notes:** Reverse diagnostic from cylindrical volume and equal length to diameter.

### Sub-scenario 1.3: `similar_3d_shapes` (4 pairs)

### S09l (`similar_3d_shapes` | `negation__concept_swap` | `reverse_diagnostic` | `geometric_reasoning`)
- **C1:** The solid steel cube is larger in volume than the solid granite cube.
- **C2:** The solid steel cube is not larger in volume than the solid granite cube.
- **T1:** The steel cube's edges are longer than the granite cube's.
- **T2:** The steel cube's edges are no longer than the granite cube's.
- **Notes:** Reverse diagnostic on cubes with boundary-safe negation (`no longer than` includes equality).

### S09m (`similar_3d_shapes` | `role_swap__variable_swap` | `forward` | `geometric_reasoning`)
- **C1:** The solid amber glass sphere is wider across than the solid cobalt glass sphere.
- **C2:** The solid cobalt glass sphere is wider across than the solid amber glass sphere.
- **T1:** The amber sphere occupies more space than the cobalt sphere.
- **T2:** The cobalt sphere occupies more space than the amber sphere.
- **Notes:** Forward uniform 3D sphere scaling; exact word-bag swap in both contexts and targets.

### S09n (`similar_3d_shapes` | `polarity_flip__concept_swap` | `forward` | `geometric_reasoning` | `matched=S09o`)
- **C1:** The solid bronze cube's edges are shorter than the solid iron cube's edges.
- **C2:** The solid bronze cube's edges are longer than the solid iron cube's edges.
- **T1:** The bronze cube takes up less space than the iron cube.
- **T2:** The bronze cube takes up more space than the iron cube.
- **Notes:** Forward cube edge-to-volume scaling (`polarity_flip`).

### S09o (`similar_3d_shapes` | `polarity_flip__variable_swap` | `forward` | `geometric_reasoning` | `matched=S09n`)
- **C1:** The solid bronze cube's edges are shorter than the solid iron cube's edges.
- **C2:** The solid bronze cube's edges are longer than the solid iron cube's edges.
- **T1:** The iron cube takes up more space than the bronze cube.
- **T2:** The bronze cube takes up more space than the iron cube.
- **Notes:** Matched target entity-swap twin of `S09n`.

---

## Skill 2: `capacity_and_transfer` (`S10a–n`, 3 sub-scenarios, 14 pairs)

### Sub-scenario 2.1: `pour_transfer` (6 pairs)

### S10a (`pour_transfer` | `role_swap__variable_swap` | `forward` | `physical_relation` | `matched=S10b`)
- **C1:** Pouring tea from the yellow mug fills the empty teal mug with tea left over.
- **C2:** Pouring tea from the teal mug fills the empty yellow mug with tea left over.
- **T1:** The yellow mug holds more tea than the teal mug.
- **T2:** The teal mug holds more tea than the yellow mug.
- **Notes:** Empty-to-full observable without spilling; exact word-bag swap in contexts and targets.

### S10b (`pour_transfer` | `role_swap__concept_swap` | `forward` | `physical_relation` | `matched=S10a`)
- **C1:** Pouring tea from the yellow mug fills the empty teal mug with tea left over.
- **C2:** Pouring tea from the teal mug fills the empty yellow mug with tea left over.
- **T1:** The teal mug holds less tea than the yellow mug.
- **T2:** The teal mug holds more tea than the yellow mug.
- **Notes:** Matched `concept_swap` twin of `S10a` with reversed target subject (`teal` first).

### S10c (`pour_transfer` | `polarity_flip__concept_swap` | `reverse_diagnostic` | `physical_relation` | `target_form=fits_not_all` | `matched=S10d`)
- **C1:** The glass pitcher holds less lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.
- **C2:** The glass pitcher holds more lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.
- **T1:** All the lemonade fits inside the metal jug.
- **T2:** Not all the lemonade fits inside the metal jug.
- **Notes:** Reverse prediction from relative capacity to pour outcome.

### S10d (`pour_transfer` | `polarity_flip__concept_swap` | `reverse_diagnostic` | `physical_relation` | `target_form=stays_overflows` | `matched=S10c`)
- **C1:** The glass pitcher holds less lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.
- **C2:** The glass pitcher holds more lemonade than the metal jug. Maya slowly pours the full pitcher into the empty jug.
- **T1:** The lemonade stays inside the metal jug.
- **T2:** The lemonade overflows the metal jug.
- **Notes:** Matched negation-free target phrasing twin of `S10c` (mirrors `lid_target_form` in `fit`).

### S10e (`pour_transfer` | `negation__concept_swap` | `forward` | `physical_relation`)
- **C1:** When Sam slowly empties the full amber bottle into the empty clear carafe, the carafe overflows.
- **C2:** When Sam slowly empties the full amber bottle into the empty clear carafe, the carafe does not overflow.
- **T1:** The clear carafe holds less than the amber bottle.
- **T2:** The clear carafe holds no less than the amber bottle.
- **Notes:** Boundary-safe overflow negation (`no less` includes equal capacities).

### S10f (`pour_transfer` | `headroom_role_swap__variable_swap` | `forward` | `physical_relation`)
- **C1:** Without spilling, emptying the full blue thermos fails to fill the empty white kettle.
- **C2:** Without spilling, emptying the full white kettle fails to fill the empty blue thermos.
- **T1:** The white kettle holds more than the blue thermos.
- **T2:** The blue thermos holds more than the white kettle.
- **Notes:** Headroom mirror of overflow/leftover: full-to-empty transfer leaving room entails `target > source`; exact word-bag swap.

### Sub-scenario 2.2: `depth_compensation` (4 pairs)

### S10g (`depth_compensation` | `role_swap__concept_swap` | `forward` | `geometric_reasoning` | `target_order=A_B` | `matched=S10h,S10i`)
- **C1:** Holding equal water, two upright rectangular tanks match in inside length; tank A is wider inside than tank B.
- **C2:** Holding equal water, two upright rectangular tanks match in inside length; tank B is wider inside than tank A.
- **T1:** The water is shallower in tank A than in tank B.
- **T2:** The water is deeper in tank A than in tank B.
- **Notes:** Cross-section vs. depth compensation in rectangular tanks (`wider inside` + `shallower`/`deeper`).

### S10h (`depth_compensation` | `role_swap__concept_swap` | `forward` | `geometric_reasoning` | `target_order=B_A` | `matched=S10g`)
- **C1:** Holding equal water, two upright rectangular tanks match in inside length; tank A is wider inside than tank B.
- **C2:** Holding equal water, two upright rectangular tanks match in inside length; tank B is wider inside than tank A.
- **T1:** The water is deeper in tank B than in tank A.
- **T2:** The water is shallower in tank B than in tank A.
- **Notes:** Matched `B_A` target-subject twin of `S10g`.

### S10i (`depth_compensation` | `role_swap__variable_swap` | `forward` | `geometric_reasoning` | `matched=S10g`)
- **C1:** Holding equal water, two upright rectangular tanks match in inside length; tank A is wider inside than tank B.
- **C2:** Holding equal water, two upright rectangular tanks match in inside length; tank B is wider inside than tank A.
- **T1:** The water is shallower in tank A than in tank B.
- **T2:** The water is shallower in tank B than in tank A.
- **Notes:** Matched target entity-swap twin of `S10g`.

### S10j (`depth_compensation` | `polarity_flip__concept_swap` | `reverse_diagnostic` | `geometric_reasoning`)
- **C1:** Holding equal broth, two round straight-sided jars sit upright; broth is shallower in the white jar than the gray jar.
- **C2:** Holding equal broth, two round straight-sided jars sit upright; broth is deeper in the white jar than the gray jar.
- **T1:** The white jar is wider inside than the gray jar.
- **T2:** The white jar is narrower inside than the gray jar.
- **Notes:** Reverse diagnostic: inferring inside width from equal liquid volume and relative depth.

### Sub-scenario 2.3: `unit_filling` (4 pairs)

### S10k (`unit_filling` | `role_swap__variable_swap` | `forward` | `geometric_reasoning` | `ladle_count_basis=used` | `matched=S10l,S10m`)
- **C1:** Filling each empty pot completely with identical full ladles of broth takes fewer ladles for Eli's pot than Cora's.
- **C2:** Filling each empty pot completely with identical full ladles of broth takes fewer ladles for Cora's pot than Eli's.
- **T1:** Eli's pot can hold less broth than Cora's pot.
- **T2:** Cora's pot can hold less broth than Eli's pot.
- **Notes:** Unit-ladle 3D analogue of `patio_tiling`; exact word-bag swap in contexts and targets.

### S10l (`unit_filling` | `role_swap__concept_swap` | `forward` | `geometric_reasoning` | `ladle_count_basis=used` | `matched=S10k`)
- **C1:** Filling each empty pot completely with identical full ladles of broth takes fewer ladles for Eli's pot than Cora's.
- **C2:** Filling each empty pot completely with identical full ladles of broth takes fewer ladles for Cora's pot than Eli's.
- **T1:** Eli's pot can hold less broth than Cora's pot.
- **T2:** Eli's pot can hold more broth than Cora's pot.
- **Notes:** Matched `concept_swap` twin of `S10k`.

### S10m (`unit_filling` | `role_swap__variable_swap__remaining_stock` | `forward` | `relational_inference` | `ladle_count_basis=remaining` | `matched=S10k`)
- **C1:** From identical full kettles of broth, filling Eli's empty pot completely leaves fewer ladles left than filling Cora's.
- **C2:** From identical full kettles of broth, filling Cora's empty pot completely leaves fewer ladles left than filling Eli's.
- **T1:** Cora's pot can hold less broth than Eli's pot.
- **T2:** Eli's pot can hold less broth than Cora's pot.
- **Notes:** Leftover-stock inventory inversion (mirrors `S08f/j` `tile_count_basis`): fewer ladles remaining means larger capacity.

### S10n (`unit_filling` | `solid_pack_role_swap__variable_swap` | `forward` | `geometric_reasoning`)
- **C1:** Packing identical wooden cubes with no gaps to fill empty rectangular cartons takes more cubes for carton A than B.
- **C2:** Packing identical wooden cubes with no gaps to fill empty rectangular cartons takes more cubes for carton B than A.
- **T1:** Carton A fits more inside than carton B.
- **T2:** Carton B fits more inside than carton A.
- **Notes:** Gapless 3D unit-cube packing counterpart to liquid ladles; exact word-bag swap.

---

## Skill 3: `volume_conservation` (`S11a–n`, 4 sub-scenarios, 14 pairs)

### Sub-scenario 3.1: `liquid_pour_conservation` (4 pairs)

### S11a (`liquid_pour_conservation` | `action_change__concept_swap` | `forward` | `conservation` | `context_voice=active` | `matched=S11b`)
- **C1:** Without spilling, Maya fills an empty bottle from a bowl of juice and keeps the leftover juice.
- **C2:** Without spilling, Maya fills an empty bottle from a bowl of juice and dumps the leftover juice.
- **T1:** The volume of juice kept stays the same.
- **T2:** The volume of juice kept becomes smaller.
- **Notes:** 1-word minimal pair (`keeps` ↔ `dumps`); active baseline.

### S11b (`liquid_pour_conservation` | `action_change__concept_swap` | `forward` | `conservation` | `context_voice=passive` | `matched=S11a`)
- **C1:** Without spilling, an empty bottle is filled by Maya from a bowl of juice, and the leftover juice is kept.
- **C2:** Without spilling, an empty bottle is filled by Maya from a bowl of juice, and the leftover juice is dumped.
- **T1:** The volume of juice kept stays the same.
- **T2:** The volume of juice kept becomes smaller.
- **Notes:** Matched passive-voice counterpart of `S11a`.

### S11c (`liquid_pour_conservation` | `dimension_query_flip__concept_swap` | `forward` | `property_dissociation` | `cue_design=query_switch` | `context_voice=active` | `matched=S11d`)
- **C1:** Pouring without spilling between round straight-sided jars, Maya moves all the milk to one narrower inside and checks milk volume.
- **C2:** Pouring without spilling between round straight-sided jars, Maya moves all the milk to one narrower inside and checks milk depth.
- **T1:** That measurement stays the same.
- **T2:** That measurement becomes greater.
- **Notes:** Piagetian liquid conservation `query_switch` (active baseline).

### S11d (`liquid_pour_conservation` | `dimension_query_flip__concept_swap` | `forward` | `property_dissociation` | `cue_design=query_switch` | `context_voice=passive` | `matched=S11c`)
- **C1:** Between round straight-sided jars, all milk is moved by Maya without spilling to one narrower inside; she checks milk volume.
- **C2:** Between round straight-sided jars, all milk is moved by Maya without spilling to one narrower inside; she checks milk depth.
- **T1:** That measurement stays the same.
- **T2:** That measurement becomes greater.
- **Notes:** Matched passive-voice counterpart of `S11c`.

### Sub-scenario 3.2: `clay_reshaping` (4 pairs)

### S11e (`clay_reshaping` | `action_assignment_swap__variable_swap` | `forward` | `conservation` | `action_order=preserving_first` | `context_voice=active` | `matched=S11f,S11g`)
- **C1:** With identical solid clay balls, Leo flattens the brown ball and discards a chunk of the tan ball.
- **C2:** With identical solid clay balls, Leo flattens the tan ball and discards a chunk of the brown ball.
- **T1:** More volume remains in the brown clay than the tan clay.
- **T2:** More volume remains in the tan clay than the brown clay.
- **Notes:** Exact word-bag action-assignment swap (`preserving_first`, active baseline).

### S11f (`clay_reshaping` | `action_assignment_swap__variable_swap` | `forward` | `conservation` | `action_order=reducing_first` | `context_voice=active` | `matched=S11e`)
- **C1:** With identical solid clay balls, Leo discards a chunk of the tan ball and flattens the brown ball.
- **C2:** With identical solid clay balls, Leo discards a chunk of the brown ball and flattens the tan ball.
- **T1:** More volume remains in the brown clay than the tan clay.
- **T2:** More volume remains in the tan clay than the brown clay.
- **Notes:** Matched `action_order` (`reducing_first`) counterpart of `S11e` (mirrors `S08q`).

### S11g (`clay_reshaping` | `action_assignment_swap__variable_swap` | `forward` | `conservation` | `action_order=preserving_first` | `context_voice=passive` | `matched=S11e`)
- **C1:** With identical solid clay balls, the brown ball is flattened and a tan clay chunk is discarded by Leo.
- **C2:** With identical solid clay balls, the tan ball is flattened and a brown clay chunk is discarded by Leo.
- **T1:** More volume remains in the brown clay than the tan clay.
- **T2:** More volume remains in the tan clay than the brown clay.
- **Notes:** Matched passive-voice counterpart of `S11e`.

### S11h (`clay_reshaping` | `dimension_query_flip__concept_swap` | `forward` | `property_dissociation` | `cue_design=query_switch`)
- **C1:** Without removing any clay, Leo rolls a solid clay ball into a long thin rod and checks total volume.
- **C2:** Without removing any clay, Leo rolls a solid clay ball into a long thin rod and checks overall length.
- **T1:** That measurement stays the same.
- **T2:** That measurement becomes greater.
- **Notes:** Reshaping `query_switch`: volume conserved while overall length increases.

### Sub-scenario 3.3: `butter_block_slicing` (3 pairs)

### S11i (`butter_block_slicing` | `action_change__concept_swap` | `forward` | `conservation` | `context_voice=active` | `matched=S11j`)
- **C1:** Sam slices a solid butter block in half and keeps both pieces on the plate.
- **C2:** Sam slices a solid butter block in half and throws one piece in the trash.
- **T1:** The volume of butter kept stays the same.
- **T2:** The volume of butter kept becomes smaller.
- **Notes:** Active baseline for solid slicing conservation vs. removal.

### S11j (`butter_block_slicing` | `action_change__concept_swap` | `forward` | `conservation` | `context_voice=passive` | `matched=S11i`)
- **C1:** A solid butter block is sliced in half by Sam, and both pieces are kept on the plate.
- **C2:** A solid butter block is sliced in half by Sam, and one piece is thrown in the trash.
- **T1:** The volume of butter kept stays the same.
- **T2:** The volume of butter kept becomes smaller.
- **Notes:** Matched passive-voice counterpart of `S11i`.

### S11k (`butter_block_slicing` | `action_assignment_swap__variable_swap` | `forward` | `conservation`)
- **C1:** Sam slices identical white and yellow butter blocks, keeps both white halves, and discards one yellow half.
- **C2:** Sam slices identical white and yellow butter blocks, keeps both yellow halves, and discards one white half.
- **T1:** More volume remains in the white butter than the yellow butter.
- **T2:** More volume remains in the yellow butter than the white butter.
- **Notes:** Exact word-bag action-assignment swap for solid slicing (mirrors `S08m`).

### Sub-scenario 3.4: `cube_restacking` (3 pairs)

### S11l (`cube_restacking` | `action_change__concept_swap` | `forward` | `conservation`)
- **C1:** Nia restacks a tower of wooden cubes into a flat slab using every single cube.
- **C2:** Nia restacks a tower of wooden cubes into a flat slab after removing one cube.
- **T1:** The total cube volume in the shape stays the same.
- **T2:** The total cube volume in the shape becomes smaller.
- **Notes:** 3D analogue of `tile_rearrangement` (`S08a`).

### S11m (`cube_restacking` | `dimension_query_flip__concept_swap` | `forward` | `property_dissociation` | `cue_design=query_switch`)
- **C1:** Using every cube, Nia restacks a tall tower of wooden cubes into a flat slab and checks total cube volume.
- **C2:** Using every cube, Nia restacks a tall tower of wooden cubes into a flat slab and checks overall stack height.
- **T1:** That measurement stays the same.
- **T2:** That measurement becomes smaller.
- **Notes:** Cube-restacking `query_switch` (mirrors `S08s`): volume conserved while overall height shrinks.

### S11n (`cube_restacking` | `growth_action_change__concept_swap` | `forward` | `conservation`)
- **C1:** To make a taller shape, Nia restacks the existing wooden cubes from a flat slab into a narrow tower.
- **C2:** To make a taller shape, Nia keeps the flat slab of wooden cubes and stacks extra cubes on top.
- **T1:** The total cube volume stays the same.
- **T2:** The total cube volume becomes greater.
- **Notes:** Growth-side rearrangement vs. addition contrast (mirrors `S08r`).

---

## Skill 4: `volume_dissociation` (`S12a–m`, 5 sub-scenarios, 13 pairs)

### Sub-scenario 4.1: `wall_thickness_capacity` (3 pairs)

### S12a (`wall_thickness_capacity` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=crossed_dimensions` | `comparative=thicker` | `matched=S12b,S12c`)
- **C1:** Two rectangular boxes share identical outside dimensions, yet the oak box's walls are thicker all around than the pine box's.
- **C2:** Two rectangular boxes share identical outside dimensions, yet the pine box's walls are thicker all around than the oak box's.
- **T1:** The oak box leaves less room inside than the pine box.
- **T2:** The pine box leaves less room inside than the oak box.
- **Notes:** Reverses the `"thicker = bigger"` heuristic; exact word-bag swap in contexts and targets.

### S12b (`wall_thickness_capacity` | `role_swap__concept_swap` | `forward` | `property_dissociation` | `cue_design=crossed_dimensions` | `comparative=thicker` | `matched=S12a`)
- **C1:** Two rectangular boxes share identical outside dimensions, yet the oak box's walls are thicker all around than the pine box's.
- **C2:** Two rectangular boxes share identical outside dimensions, yet the pine box's walls are thicker all around than the oak box's.
- **T1:** The pine box leaves more room inside than the oak box.
- **T2:** The pine box leaves less room inside than the oak box.
- **Notes:** Matched `concept_swap` twin of `S12a` with reversed target subject (`pine` first).

### S12c (`wall_thickness_capacity` | `role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=crossed_dimensions` | `comparative=thinner` | `matched=S12a`)
- **C1:** Two rectangular boxes share identical outside dimensions, yet the pine box's walls are thinner all around than the oak box's.
- **C2:** Two rectangular boxes share identical outside dimensions, yet the oak box's walls are thinner all around than the pine box's.
- **T1:** The oak box leaves less room inside than the pine box.
- **T2:** The pine box leaves less room inside than the oak box.
- **Notes:** Matched comparative-polarity twin of `S12a` (`thinner` replaces `thicker`, subjects reversed, identical targets).

### Sub-scenario 4.2: `volume_vs_surface_area` (2 pairs)

### S12d (`volume_vs_surface_area` | `dimension_query_flip__concept_swap` | `forward` | `property_dissociation` | `cue_design=query_switch` | `context_voice=active` | `matched=S12e`)
- **C1:** Tessa cuts a solid wax block in two, keeping both halves, and checks total volume.
- **C2:** Tessa cuts a solid wax block in two, keeping both halves, and checks total surface area.
- **T1:** That measurement stays the same.
- **T2:** That measurement becomes greater.
- **Notes:** Dissociates 3D volume (conserved) from 2D exposed surface area (increases); active baseline.

### S12e (`volume_vs_surface_area` | `dimension_query_flip__concept_swap` | `forward` | `property_dissociation` | `cue_design=query_switch` | `context_voice=passive` | `matched=S12d`)
- **C1:** A solid wax block is cut in two by Tessa, keeping both halves, and she checks total volume.
- **C2:** A solid wax block is cut in two by Tessa, keeping both halves, and she checks total surface area.
- **T1:** That measurement stays the same.
- **T2:** That measurement becomes greater.
- **Notes:** Matched passive-voice counterpart of `S12d`.

### Sub-scenario 4.3: `container_height_vs_liquid` (3 pairs)

### S12f (`container_height_vs_liquid` | `dimension_change__concept_swap` | `forward` | `property_dissociation` | `cue_design=irrelevant_dimension` | `clause_order=matching_first` | `matched=S12g`)
- **C1:** Two upright tin cans match in inside width and oil depth; the silver can is taller than the black can.
- **C2:** Two upright tin cans match in inside width and height; the silver can holds deeper oil than the black can.
- **T1:** Both tin cans hold the same amount of oil.
- **T2:** The silver tin can holds more oil than the black.
- **Notes:** Overall container height is irrelevant when inside width and oil depth match (mirrors `S07d`).

### S12g (`container_height_vs_liquid` | `dimension_change__concept_swap` | `forward` | `property_dissociation` | `cue_design=irrelevant_dimension` | `clause_order=comparison_first` | `matched=S12f`)
- **C1:** The silver can is taller than the black can; both upright tin cans match in inside width and oil depth.
- **C2:** The silver can holds deeper oil than the black can; both upright tin cans match in inside width and height.
- **T1:** Both tin cans hold the same amount of oil.
- **T2:** The silver tin can holds more oil than the black.
- **Notes:** Matched `clause_order` (`comparison_first`) twin of `S12f` (mirrors `S07e/f`).

### S12h (`container_height_vs_liquid` | `crossed_height_role_swap__variable_swap` | `forward` | `property_dissociation` | `cue_design=crossed_dimensions`)
- **C1:** Matching in inside width, the upright olive tin can is taller yet holds shallower oil than the gold tin can.
- **C2:** Matching in inside width, the upright gold tin can is taller yet holds shallower oil than the olive tin can.
- **T1:** The gold tin can holds more oil than the olive tin can.
- **T2:** The olive tin can holds more oil than the gold tin can.
- **Notes:** Crossed overall height vs. oil depth (`taller` opposes `more oil`); exact word-bag swap in contexts and targets.

### Sub-scenario 4.4: `weight_vs_displacement` (3 pairs)

### S12i (`weight_vs_displacement` | `competing_cue_aligned__concept_swap` | `forward` | `property_dissociation` | `cue_alignment=aligned` | `matched=S12j`)
- **C1:** Fully submerged in water, the solid metal red sphere is wider and heavier than the solid metal blue sphere.
- **C2:** Fully submerged in water, the solid metal red sphere is narrower and lighter than the solid metal blue sphere.
- **T1:** The red sphere displaces more water.
- **T2:** The red sphere displaces less water.
- **Notes:** Aligned half of the competing-cue 2×2 from `ANNOTATIONS.md`.

### S12j (`weight_vs_displacement` | `competing_cue_conflicting__concept_swap` | `forward` | `property_dissociation` | `cue_alignment=conflicting` | `matched=S12i,S12k`)
- **C1:** Fully submerged in water, the solid metal red sphere is wider and lighter than the solid metal blue sphere.
- **C2:** Fully submerged in water, the solid metal red sphere is narrower and heavier than the solid metal blue sphere.
- **T1:** The red sphere displaces more water.
- **T2:** The red sphere displaces less water.
- **Notes:** Conflicting half of the competing-cue 2×2 (weight opposes external volume).

### S12k (`weight_vs_displacement` | `competing_cue_conflicting__variable_swap` | `forward` | `property_dissociation` | `cue_alignment=conflicting` | `matched=S12j`)
- **C1:** Fully submerged in water, the solid metal red sphere is wider and lighter than the solid metal blue sphere.
- **C2:** Fully submerged in water, the solid metal blue sphere is wider and lighter than the solid metal red sphere.
- **T1:** The red sphere displaces more water than the blue.
- **T2:** The blue sphere displaces more water than the red.
- **Notes:** Exact word-bag swap counterpart of `S12j` in both contexts and targets, controlling for subject anchoring.

### Sub-scenario 4.5: `fullness_vs_liquid_volume` (2 pairs)

![Cider poured into the glass and pitcher for both pairs](cider.svg)

### S12l (`fullness_vs_liquid_volume` | `quantity_change__concept_swap` | `forward` | `property_dissociation` | `target_order=A_B` | `matched=S12m`)
- **C1:** Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with one cup.
- **C2:** Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with two cups.
- **T1:** The pitcher now contains as much cider as the glass.
- **T2:** The pitcher now contains more cider than the glass.
- **Notes:** Dissociates fill fraction (`completely` vs. `partly full`) from actual liquid volume (`pitcher` first in targets).

### S12m (`fullness_vs_liquid_volume` | `quantity_change__concept_swap` | `forward` | `property_dissociation` | `target_order=B_A` | `matched=S12l`)
- **C1:** Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with one cup.
- **C2:** Mia fills an empty glass with one cup of cider. She partly fills an empty pitcher with two cups.
- **T1:** The glass now contains as much cider as the pitcher.
- **T2:** The glass now contains less cider than the pitcher.
- **Notes:** Matched `B_A` target-subject twin of `S12l` (`glass` first in targets, reversing `more` to `less`).
